/-
Buffer view, heap-framing, and `execCopyStmt` soundness/completeness lemmas supporting
the end-to-end verification of `buildPipeline` in `Slinky.Builder.Soundness`.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Input.Semantics
public import Slinky.Output.Semantics
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Emit

@[expose] public section

namespace Slinky.Builder

/-! ### Structural Predicates on `BufferVal` -/

/-- Every axis term in `b.coordMap` references an axis strictly below `b.rank`. -/
def CoordMapInRange (b : BufferVal) : Prop :=
  ∀ ae ∈ b.coordMap, ∀ p ∈ ae.terms, p.1 < b.rank

/-- Every dimension of `b` has non-zero stride (no broadcast dimensions). -/
def NonBroadcast (b : BufferVal) : Prop :=
  ∀ d ∈ b.dims, d.stride ≠ 0

/-- Distinct coordinates within `b.ContainsCoord` (differing on some axis `< b.rank`)
    map to distinct folded storage keys in an allocation with dimensions `allocDims`. -/
def InjectiveStorage (b : BufferVal) (allocDims : List DimVal) : Prop :=
  ∀ c₁ c₂ : Coord, b.ContainsCoord c₁ → b.ContainsCoord c₂ →
    foldCoord allocDims (b.toAllocCoord c₁) = foldCoord allocDims (b.toAllocCoord c₂) →
    ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0

/-- Truncate/pad a coordinate `c` to canonical length `n`. -/
def canonCoord (n : Nat) (c : Coord) : Coord :=
  (List.range n).map (fun d => c.getD d 0)

theorem canonCoord_length (n : Nat) (c : Coord) : (canonCoord n c).length = n := by
  simp [canonCoord]

theorem canonCoord_getD {n d : Nat} (hd : d < n) (c : Coord) :
    (canonCoord n c).getD d 0 = c.getD d 0 := by
  simp [canonCoord, List.getD_eq_getElem?_getD, List.getElem?_range hd]

theorem canonCoord_of_length {n : Nat} {c : Coord} (hl : c.length = n) :
    canonCoord n c = c := by
  apply List.ext_getElem
  · simp [canonCoord, hl]
  · intro i h1 h2
    simp only [canonCoord, List.getElem_map, List.getElem_range]
    simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2]

/-! ### `CoordMapInRange` & Congruence Lemmas -/

theorem axisExpr_eval_congr {ae : AxisExpr} {c₁ c₂ : Coord}
    (h : ∀ p ∈ ae.terms, c₁.getD p.1 0 = c₂.getD p.1 0) :
    ae.eval c₁ = ae.eval c₂ := by
  unfold AxisExpr.eval
  congr 1
  suffices ∀ (ts : List (Nat × Int)) (acc : Int),
      (∀ p ∈ ts, c₁.getD p.1 0 = c₂.getD p.1 0) →
      ts.foldl (fun a (d, s) => a + s * c₁.getD d 0) acc =
      ts.foldl (fun a (d, s) => a + s * c₂.getD d 0) acc from
    this ae.terms 0 h
  intro ts
  induction ts with
  | nil => intro acc _; rfl
  | cons p rest ih =>
    intro acc hp
    rcases p with ⟨d, s⟩
    simp only [List.foldl_cons]
    rw [hp (d, s) List.mem_cons_self]
    exact ih _ (fun q hq => hp q (List.mem_cons_of_mem _ hq))

theorem toAllocCoord_congr {b : BufferVal} (hr : CoordMapInRange b) {c₁ c₂ : Coord}
    (h : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) :
    b.toAllocCoord c₁ = b.toAllocCoord c₂ := by
  unfold BufferVal.toAllocCoord CoordMap.eval
  apply List.map_congr_left
  intro ae hae
  exact axisExpr_eval_congr fun p hp => h p.1 (hr ae hae p hp)

theorem containsCoord_congr (b : BufferVal) {c₁ c₂ : Coord}
    (h : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) :
    b.containsCoord c₁ = b.containsCoord c₂ := by
  unfold BufferVal.containsCoord
  apply Bool.eq_iff_iff.mpr
  simp only [List.all_eq_true, Prod.forall]
  constructor <;> intro hall d i hmem
  · have hi : i < b.dims.length := by
      obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hmem
      have hk' : k < b.dims.length := by simpa using hk
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hget; omega
    rw [← h i hi]; exact hall d i hmem
  · have hi : i < b.dims.length := by
      obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hmem
      have hk' : k < b.dims.length := by simpa using hk
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hget; omega
    rw [h i hi]; exact hall d i hmem

theorem ContainsCoord_congr (b : BufferVal) {c₁ c₂ : Coord}
    (h : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) :
    b.ContainsCoord c₁ ↔ b.ContainsCoord c₂ := by
  constructor <;> intro hc i d hd
  · have hi : i < b.rank := (List.getElem?_eq_some_iff.mp hd).1
    rw [← h i hi]; exact hc i d hd
  · have hi : i < b.rank := (List.getElem?_eq_some_iff.mp hd).1
    rw [h i hi]; exact hc i d hd

theorem readBuf_congr (h : Heap) {b : BufferVal} (hr : CoordMapInRange b) {c₁ c₂ : Coord}
    (heq : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) :
    h.readBuf b c₁ = h.readBuf b c₂ := by
  unfold Heap.readBuf
  rw [containsCoord_congr b heq, toAllocCoord_congr hr heq]

theorem coordMapInRange_identity (dims : List DimVal) (backing : BufBacking) (es : Int) :
    CoordMapInRange ⟨backing, es, dims, CoordMap.identity dims.length⟩ := by
  intro ae hae p hp
  simp only [CoordMap.identity, List.mem_map, List.mem_range] at hae
  rcases hae with ⟨d, hd, rfl⟩
  simp only [AxisExpr.var, List.mem_singleton] at hp
  rw [hp]; exact hd

theorem coordMapInRange_ofConst (cb : ConstBuffer) :
    CoordMapInRange (BufferVal.ofConst cb) :=
  coordMapInRange_identity cb.dims (.const cb) cb.elemSize

theorem coordMapInRange_alloc (h : Heap) (dims : List DimVal) (es : Int) (st : MemoryType) :
    CoordMapInRange (h.alloc dims es st).2.1 :=
  coordMapInRange_identity dims _ es

theorem injectiveStorage_identity_unfolded (dims : List DimVal) (backing : BufBacking) (es : Int)
    (hNb : ∀ d ∈ dims, d.stride ≠ 0) (hUnf : ∀ d ∈ dims, d.foldFactor ≤ 0) :
    InjectiveStorage ⟨backing, es, dims, CoordMap.identity dims.length⟩ dims := by
  intro c₁ c₂ _ _ hfold d hd
  have hd' : d < dims.length := hd
  have h1 : (foldCoord dims (CoordMap.eval (CoordMap.identity dims.length) c₁))[d]? =
      some (c₁.getD d 0) := by
    have hD : dims[d] ∈ dims := List.getElem_mem hd'
    have hStr : (dims[d].stride == 0) = false := beq_false_of_ne (hNb _ hD)
    have hF : ¬ dims[d].foldFactor > 0 := by have := hUnf _ hD; omega
    simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hd',
      Nat.zero_add, Option.map_some, Option.some.injEq]
    simp only [CoordMap.eval, CoordMap.identity, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range hd', Option.map_some, Option.getD_some, AxisExpr.eval_var,
      DimVal.slotCoord, hStr, Bool.false_eq_true, ↓reduceIte, hF]
  have h2 : (foldCoord dims (CoordMap.eval (CoordMap.identity dims.length) c₂))[d]? =
      some (c₂.getD d 0) := by
    have hD : dims[d] ∈ dims := List.getElem_mem hd'
    have hStr : (dims[d].stride == 0) = false := beq_false_of_ne (hNb _ hD)
    have hF : ¬ dims[d].foldFactor > 0 := by have := hUnf _ hD; omega
    simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hd',
      Nat.zero_add, Option.map_some, Option.some.injEq]
    simp only [CoordMap.eval, CoordMap.identity, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range hd', Option.map_some, Option.getD_some, AxisExpr.eval_var,
      DimVal.slotCoord, hStr, Bool.false_eq_true, ↓reduceIte, hF]
  have hEq := congrArg (·[d]?) hfold
  dsimp only [BufferVal.toAllocCoord] at hEq
  rw [h1, h2, Option.some.injEq] at hEq
  exact hEq

theorem foldCoord_congr (dims : List DimVal) {c₁ c₂ : Coord}
    (h : ∀ d < dims.length, c₁.getD d 0 = c₂.getD d 0) :
    foldCoord dims c₁ = foldCoord dims c₂ := by
  apply List.ext_getElem?
  intro d
  simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx]
  cases hget : dims[d]? with
  | none => rfl
  | some dv =>
    have hd : d < dims.length := (List.getElem?_eq_some_iff.mp hget).1
    simp only [Nat.zero_add, Option.map_some, Option.some.injEq]
    rw [h d hd]

theorem toAllocCoord_identity_getD {b : BufferVal} (hCM : b.coordMap = CoordMap.identity b.rank)
    (c : Coord) {d : Nat} (hd : d < b.rank) :
    (b.toAllocCoord c).getD d 0 = c.getD d 0 := by
  unfold BufferVal.toAllocCoord
  rw [hCM]
  simp only [CoordMap.eval, CoordMap.identity, List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_range hd, Option.map_some, Option.getD_some, AxisExpr.eval_var]

/-- Folded ring-buffer injectivity over an active coordinate window:
    if `c₁, c₂` lie in a per-dimension window `[lo_d, hi_d]` of width `≤ allocDims[d].foldFactor`
    on every folded dimension (`foldFactor > 0`), and every dimension is non-broadcast (`stride ≠ 0`),
    then colliding folded storage keys imply identical coordinates on all `d < allocDims.length`. -/
theorem foldCoord_eq_imp_coord_eq_of_window {allocDims : List DimVal} {c₁ c₂ : Coord}
    (hNb : ∀ d ∈ allocDims, d.stride ≠ 0)
    (hWin : ∀ (d : Nat) (dv : DimVal), allocDims[d]? = some dv → dv.foldFactor > 0 →
      ∃ lo hi : Int, lo ≤ c₁.getD d 0 ∧ c₁.getD d 0 ≤ hi ∧
        lo ≤ c₂.getD d 0 ∧ c₂.getD d 0 ≤ hi ∧ hi - lo + 1 ≤ dv.foldFactor)
    (hFold : foldCoord allocDims c₁ = foldCoord allocDims c₂) :
    ∀ d < allocDims.length, c₁.getD d 0 = c₂.getD d 0 := by
  intro d hd
  have hEq := congrArg (·[d]?) hFold
  have hD : allocDims[d] ∈ allocDims := List.getElem_mem hd
  have hStr : (allocDims[d].stride == 0) = false := beq_false_of_ne (hNb _ hD)
  simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hd,
    Nat.zero_add, Option.map_some, Option.some.injEq, DimVal.slotCoord, hStr,
    Bool.false_eq_true, ↓reduceIte] at hEq
  by_cases hF : allocDims[d].foldFactor > 0
  · simp only [hF, ↓reduceIte] at hEq
    obtain ⟨lo, hi, h1a, h1b, h2a, h2b, hW⟩ := hWin d allocDims[d] (List.getElem?_eq_getElem hd) hF
    exact eq_of_slinkyMod_eq_of_dist_lt hF (by omega) (by omega) hEq
  · simp only [hF, ↓reduceIte] at hEq
    exact hEq

/-- A buffer view with `CoordMap.identity` whose `dims` have `extent ≤ allocDims[d].foldFactor`
    on every folded dimension satisfies `InjectiveStorage b allocDims`. -/
theorem injectiveStorage_folded_of_extent_le {b : BufferVal} {allocDims : List DimVal}
    (hCM : b.coordMap = CoordMap.identity b.rank)
    (hLen : b.rank = allocDims.length)
    (hNbA : ∀ d ∈ allocDims, d.stride ≠ 0)
    (hNbB : NonBroadcast b)
    (hExt : ∀ (d : Nat) (dvB dvA : DimVal),
      b.dims[d]? = some dvB → allocDims[d]? = some dvA → dvA.foldFactor > 0 →
      dvB.extent ≤ dvA.foldFactor) :
    InjectiveStorage b allocDims := by
  intro c₁ c₂ hc₁ hc₂ hFold d hd
  have hFold' : foldCoord allocDims c₁ = foldCoord allocDims c₂ := by
    have h1 : foldCoord allocDims (b.toAllocCoord c₁) = foldCoord allocDims c₁ :=
      foldCoord_congr allocDims fun i hi => toAllocCoord_identity_getD hCM c₁ (by omega)
    have h2 : foldCoord allocDims (b.toAllocCoord c₂) = foldCoord allocDims c₂ :=
      foldCoord_congr allocDims fun i hi => toAllocCoord_identity_getD hCM c₂ (by omega)
    rw [← h1, ← h2]; exact hFold
  refine foldCoord_eq_imp_coord_eq_of_window hNbA ?_ hFold' d (by omega)
  intro i dvA hiA hF
  have hiB : i < b.dims.length := by have := (List.getElem?_eq_some_iff.mp hiA).1; unfold BufferVal.rank at hLen; omega
  set dvB := b.dims[i]
  have hStrB : dvB.stride ≠ 0 := hNbB dvB (List.getElem_mem hiB)
  have hIn1 := hc₁ i dvB (List.getElem?_eq_getElem hiB)
  have hIn2 := hc₂ i dvB (List.getElem?_eq_getElem hiB)
  rcases hIn1 with hZ | ⟨h1a, h1b⟩
  · exact absurd hZ hStrB
  · rcases hIn2 with hZ | ⟨h2a, h2b⟩
    · exact absurd hZ hStrB
    · have hE := hExt i dvB dvA (List.getElem?_eq_getElem hiB) hiA hF
      unfold DimVal.extent at hE
      have hLe : dvB.min ≤ dvB.max := by omega
      simp only [hLe, ↓reduceIte] at hE
      exact ⟨dvB.min, dvB.max, h1a, h1b, h2a, h2b, hE⟩

/-- A buffer whose every folded dimension has `extent ≤ foldFactor` is `NonSelfAliased`. -/
theorem nonSelfAliased_of_fold_ge_extent {b : BufferVal}
    (hBound : ∀ (d : Nat) (dv : DimVal), b.dims[d]? = some dv →
      dv.stride = 0 ∨ dv.foldFactor ≤ 0 ∨ dv.extent ≤ dv.foldFactor) :
    NonSelfAliased b := by
  intro dv hdv
  obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hdv
  exact hBound d b.dims[d] (List.getElem?_eq_getElem hd)

/-- Every dimension `d` of `b.dims` lies inside the optional bounds `eBox[d]?`
    (useful for proving `dv.extent ≤ foldFactor` even when another dimension of `b` is empty). -/
def DimBoundedByBox (b : BufferVal) (eBox : List (Option Int × Option Int)) : Prop :=
  ∀ (d : Nat) (dv : DimVal) (lo? hi? : Option Int),
    b.dims[d]? = some dv → eBox[d]? = some (lo?, hi?) →
    (∀ lo, lo? = some lo → lo ≤ dv.min) ∧ (∀ hi, hi? = some hi → dv.max ≤ hi)

/-! ### `ContainsCoord` & Domain Equivalence -/

theorem containsCoord_iff (b : BufferVal) (c : Coord) :
    b.containsCoord c = true ↔ b.ContainsCoord c := by
  unfold BufferVal.containsCoord BufferVal.ContainsCoord
  rw [List.all_eq_true]
  constructor
  · intro hall i d hd
    have hi : i < b.dims.length := (List.getElem?_eq_some_iff.mp hd).1
    have hmem : (d, i) ∈ b.dims.zipIdx := by
      rw [List.mem_iff_getElem]
      refine ⟨i, by simp [hi], ?_⟩
      rw [List.getElem_zipIdx]
      have hEq : b.dims[i] = d := Option.some.inj (by rw [← List.getElem?_eq_getElem hi, hd])
      simp [hEq]
    exact (DimVal.contains_iff d _).mp (hall (d, i) hmem)
  · intro hc p hp
    rcases p with ⟨d, i⟩
    obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hp
    have hk' : k < b.dims.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
    rcases hget with ⟨hd, hi⟩; simp at hi; subst hi
    exact (DimVal.contains_iff d _).mpr (hc k d (by rw [List.getElem?_eq_getElem hk', hd]))

theorem mathBuf_containsCoord_iff (m : MathBuf) (c : Coord) :
    m.containsCoord c = true ↔ m.ContainsCoord c := by
  unfold MathBuf.containsCoord MathBuf.ContainsCoord
  rw [List.all_eq_true]
  constructor
  · intro hall i d hd
    have hi : i < m.dims.length := (List.getElem?_eq_some_iff.mp hd).1
    have hmem : (d, i) ∈ m.dims.zipIdx := by
      rw [List.mem_iff_getElem]
      refine ⟨i, by simp [hi], ?_⟩
      rw [List.getElem_zipIdx]
      have hEq : m.dims[i] = d := Option.some.inj (by rw [← List.getElem?_eq_getElem hi, hd])
      simp [hEq]
    exact (DimVal.contains_iff d _).mp (hall (d, i) hmem)
  · intro hc p hp
    rcases p with ⟨d, i⟩
    obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hp
    have hk' : k < m.dims.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
    rcases hget with ⟨hd, hi⟩; simp at hi; subst hi
    exact (DimVal.contains_iff d _).mpr (hc k d (by rw [List.getElem?_eq_getElem hk', hd]))

theorem containsCoord_iff_domain {b : BufferVal} (hNb : NonBroadcast b) (c : Coord) :
    b.ContainsCoord c ↔ Box.ContainsCoord b.domain c := by
  unfold BufferVal.ContainsCoord Box.ContainsCoord BufferVal.domain
  constructor
  · intro hc d iv hd
    rw [List.getElem?_map] at hd
    cases hb : b.dims[d]? with
    | none => simp [hb] at hd
    | some dv =>
      simp only [hb, Option.map_some, Option.some.injEq] at hd; subst hd
      rcases hc d dv hb with hStr | hBnd
      · exact absurd hStr (hNb dv (List.mem_of_getElem? hb))
      · exact hBnd
  · intro hc d dv hd
    right
    exact hc d dv.bounds (by simp [hd])

theorem isEmpty_iff_no_coord {b : BufferVal} (hNb : NonBroadcast b) :
    b.isEmpty = true ↔ ∀ c : Coord, ¬ b.ContainsCoord c := by
  unfold BufferVal.isEmpty
  rw [List.any_eq_true]
  constructor
  · rintro ⟨d, hd, hEmp⟩ c hc
    obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hd
    have h1 := hc i d (by rw [List.getElem?_eq_getElem hi, hgi])
    rcases h1 with hStr | hBnd
    · exact hNb d hd hStr
    · simp only [DimVal.isEmpty, decide_eq_true_eq] at hEmp; omega
  · intro hNo
    by_contra hAll
    push Not at hAll
    let c₀ : Coord := b.dims.map (·.min)
    apply hNo c₀
    intro i d hd
    have hi : i < b.dims.length := (List.getElem?_eq_some_iff.mp hd).1
    have hNe : ¬ d.isEmpty = true := hAll d (List.mem_of_getElem? hd)
    simp only [DimVal.isEmpty, decide_eq_true_eq] at hNe
    right
    have hget : c₀.getD i 0 = d.min := by
      simp [c₀, List.getD_eq_getElem?_getD, hd]
    rw [hget]; omega

/-! ### `cropDim` and `cropBuffer` Lemmas -/

theorem cropDim_nonBroadcast {b : BufferVal} (hNb : NonBroadcast b) (d : Nat) (lo hi : Int) :
    NonBroadcast (b.cropDim d lo hi) := by
  unfold BufferVal.cropDim NonBroadcast
  split
  · rename_i hd
    intro dv hdv
    obtain ⟨i, hi', hgi⟩ := List.getElem_of_mem hdv
    by_cases hid : i = d
    · subst hid
      simp only [List.getElem_set_self] at hgi; subst hgi
      exact hNb b.dims[i] (List.getElem_mem hd)
    · rw [List.getElem_set_ne (Ne.symm hid)] at hgi; subst hgi
      exact hNb _ (List.getElem_mem (by simpa using hi'))
  · exact hNb

theorem cropDim_nonSelfAliased {b : BufferVal} (hNsa : NonSelfAliased b) (d : Nat) (lo hi : Int) :
    NonSelfAliased (b.cropDim d lo hi) := by
  unfold BufferVal.cropDim NonSelfAliased
  split
  · rename_i hd
    intro dv hdv
    obtain ⟨i, hi', hgi⟩ := List.getElem_of_mem hdv
    by_cases hid : i = d
    · subst hid
      simp only [List.getElem_set_self] at hgi; subst hgi
      have hOld := hNsa _ (List.getElem_mem hd)
      rcases hOld with h1 | h2 | h3
      · exact Or.inl h1
      · exact Or.inr (Or.inl h2)
      · right; right
        simp only [DimVal.extent] at h3 ⊢
        split at h3 <;> split <;> omega
    · rw [List.getElem_set_ne (Ne.symm hid)] at hgi; subst hgi
      exact hNsa _ (List.getElem_mem (by simpa using hi'))
  · exact hNsa

theorem coordMapInRange_cropDim {b : BufferVal} (hr : CoordMapInRange b) (d : Nat) (lo hi : Int) :
    CoordMapInRange (b.cropDim d lo hi) := by
  intro ae hae p hp
  rw [BufferVal.cropDim_rank]
  rw [BufferVal.cropDim_coordMap] at hae
  exact hr ae hae p hp

theorem cropDim_backing_cases (b : BufferVal) (d : Nat) (lo hi : Int) :
    (b.cropDim d lo hi).backing = b.backing ∨ (b.cropDim d lo hi).backing = .none := by
  unfold BufferVal.cropDim
  split
  · dsimp only; split <;> simp
  · exact Or.inl rfl

theorem cropDim_containsCoord_iff {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (hStr : b.dims[d].stride ≠ 0) (lo hi : Int) (c : Coord) :
    (b.cropDim d lo hi).ContainsCoord c ↔
      b.ContainsCoord c ∧ lo ≤ c.getD d 0 ∧ c.getD d 0 ≤ hi := by
  unfold BufferVal.cropDim BufferVal.ContainsCoord
  simp only [hd, ↓reduceDIte]
  let newDim : DimVal := ⟨max lo b.dims[d].min, min hi b.dims[d].max, b.dims[d].stride, b.dims[d].foldFactor⟩
  constructor
  · intro hc
    have hD : newDim.Contains (c.getD d 0) := hc d newDim (List.getElem?_set_self hd)
    refine ⟨fun i dv hi' => ?_, ?_⟩
    · by_cases hid : i = d
      · subst hid
        have hEq : dv = b.dims[i] := Option.some.inj (by rw [← hi', List.getElem?_eq_getElem hd])
        subst hEq
        rcases hD with hS | hB
        · exact absurd hS hStr
        · right; dsimp only [newDim] at hB; omega
      · exact hc i dv (by rw [List.getElem?_set_ne (Ne.symm hid)]; exact hi')
    · rcases hD with hS | hB
      · exact absurd hS hStr
      · dsimp only [newDim] at hB; omega
  · rintro ⟨hc, hlo, hhi⟩ i dv hi'
    by_cases hid : i = d
    · subst hid
      rw [List.getElem?_set_self hd, Option.some.injEq] at hi'; subst hi'
      have hOld := hc i b.dims[i] (List.getElem?_eq_getElem hd)
      rcases hOld with hS | hB
      · exact absurd hS hStr
      · right; dsimp only; omega
    · rw [List.getElem?_set_ne (Ne.symm hid)] at hi'
      exact hc i dv hi'

theorem cropDim_backing_eq_of_contains {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (hStr : b.dims[d].stride ≠ 0) (lo hi : Int) {c : Coord}
    (hc : (b.cropDim d lo hi).ContainsCoord c) :
    (b.cropDim d lo hi).backing = b.backing := by
  let newDim : DimVal := ⟨max lo b.dims[d].min, min hi b.dims[d].max, b.dims[d].stride, b.dims[d].foldFactor⟩
  have h1 : newDim.Contains (c.getD d 0) := by
    unfold BufferVal.ContainsCoord BufferVal.cropDim at hc
    simp only [hd, ↓reduceDIte] at hc
    exact hc d newDim (List.getElem?_set_self hd)
  unfold BufferVal.cropDim
  simp only [hd, ↓reduceDIte]
  rcases h1 with hS | hB
  · exact absurd hS hStr
  · dsimp only [newDim] at hB
    have hNotLt : ¬ (min hi b.dims[d].max < max lo b.dims[d].min) := by omega
    simp [hNotLt]

theorem injectiveStorage_cropDim {b : BufferVal} {allocDims : List DimVal}
    (hInj : InjectiveStorage b allocDims) (hNb : NonBroadcast b) (d : Nat) (lo hi : Int) :
    InjectiveStorage (b.cropDim d lo hi) allocDims := by
  intro c₁ c₂ h1 h2 hfold k hk
  rw [BufferVal.cropDim_rank] at hk
  unfold BufferVal.toAllocCoord at hfold
  rw [BufferVal.cropDim_coordMap] at hfold
  by_cases hd : d < b.dims.length
  · have hStr := hNb _ (List.getElem_mem hd)
    exact hInj c₁ c₂
      ((cropDim_containsCoord_iff hd hStr lo hi c₁).mp h1).1
      ((cropDim_containsCoord_iff hd hStr lo hi c₂).mp h2).1 hfold k hk
  · unfold BufferVal.cropDim at h1 h2
    simp only [hd, ↓reduceDIte] at h1 h2
    exact hInj c₁ c₂ h1 h2 hfold k hk

theorem cropDim_readBuf_eq (h : Heap) {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (hStr : b.dims[d].stride ≠ 0) (lo hi : Int) {c : Coord}
    (hc : (b.cropDim d lo hi).ContainsCoord c) :
    h.readBuf (b.cropDim d lo hi) c = h.readBuf b c := by
  have hOrig : b.ContainsCoord c := ((cropDim_containsCoord_iff hd hStr lo hi c).mp hc).1
  have hBack := cropDim_backing_eq_of_contains hd hStr lo hi hc
  unfold Heap.readBuf
  rw [(containsCoord_iff _ _).mpr hc, (containsCoord_iff _ _).mpr hOrig]
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  unfold BufferVal.toAllocCoord
  rw [BufferVal.cropDim_coordMap, hBack]

theorem cropBuffer_rank (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).rank = b.rank := by
  unfold BufferVal.cropBuffer
  suffices ∀ (ps : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      (ps.foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max)
        else c) cur).rank = cur.rank from this _ b
  intro ps
  induction ps with
  | nil => intro cur; rfl
  | cons p rest ih =>
    intro cur; rcases p with ⟨⟨lo?, hi?⟩, d⟩
    simp only [List.foldl_cons]
    rw [ih]
    split
    · exact BufferVal.cropDim_rank cur d _ _
    · rfl

theorem cropBuffer_coordMap (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).coordMap = b.coordMap := by
  unfold BufferVal.cropBuffer
  suffices ∀ (ps : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      (ps.foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max)
        else c) cur).coordMap = cur.coordMap from this _ b
  intro ps
  induction ps with
  | nil => intro cur; rfl
  | cons p rest ih =>
    intro cur; rcases p with ⟨⟨lo?, hi?⟩, d⟩
    simp only [List.foldl_cons]
    rw [ih]
    split
    · exact BufferVal.cropDim_coordMap cur d _ _
    · rfl

theorem coordMapInRange_cropBuffer {b : BufferVal} (hr : CoordMapInRange b)
    (bounds : List (Option Int × Option Int)) :
    CoordMapInRange (b.cropBuffer bounds) := by
  intro ae hae p hp
  rw [cropBuffer_rank]
  rw [cropBuffer_coordMap] at hae
  exact hr ae hae p hp

theorem cropBuffer_nonBroadcast {b : BufferVal} (hNb : NonBroadcast b)
    (bounds : List (Option Int × Option Int)) :
    NonBroadcast (b.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (ps : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      NonBroadcast cur →
      NonBroadcast (ps.foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max)
        else c) cur) from this _ b hNb
  intro ps
  induction ps with
  | nil => intro cur h; exact h
  | cons p rest ih =>
    intro cur h; rcases p with ⟨⟨lo?, hi?⟩, d⟩
    simp only [List.foldl_cons]
    apply ih
    split
    · exact cropDim_nonBroadcast h d _ _
    · exact h

theorem cropBuffer_nonSelfAliased {b : BufferVal} (hNsa : NonSelfAliased b)
    (bounds : List (Option Int × Option Int)) :
    NonSelfAliased (b.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (ps : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      NonSelfAliased cur →
      NonSelfAliased (ps.foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max)
        else c) cur) from this _ b hNsa
  intro ps
  induction ps with
  | nil => intro cur h; exact h
  | cons p rest ih =>
    intro cur h; rcases p with ⟨⟨lo?, hi?⟩, d⟩
    simp only [List.foldl_cons]
    apply ih
    split
    · exact cropDim_nonSelfAliased h d _ _
    · exact h

theorem cropBuffer_backing_cases (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).backing = b.backing ∨ (b.cropBuffer bounds).backing = .none := by
  unfold BufferVal.cropBuffer
  suffices ∀ (ps : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      (ps.foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max)
        else c) cur).backing = cur.backing ∨
      (ps.foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max)
        else c) cur).backing = .none from this _ b
  intro ps
  induction ps with
  | nil => intro cur; exact Or.inl rfl
  | cons p rest ih =>
    intro cur; rcases p with ⟨⟨lo?, hi?⟩, d⟩
    simp only [List.foldl_cons]
    split
    · rcases ih (cur.cropDim d _ _) with h1 | h2
      · rw [h1]; exact cropDim_backing_cases cur d _ _
      · exact Or.inr h2
    · exact ih cur

/-- Generalized `cropBuffer` characterization: holds whenever every constrained dimension
    in `bounds` is `< b.rank` and has non-zero stride in `b`. -/
theorem cropBuffer_containsCoord_and_backing {b : BufferVal}
    {bounds : List (Option Int × Option Int)}
    (hLen : bounds.length ≤ b.rank)
    (hStr : ∀ (d : Nat) (lo? hi? : Option Int), bounds[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (b.dim d).stride ≠ 0) :
    (∀ c : Coord, (b.cropBuffer bounds).ContainsCoord c ↔
      b.ContainsCoord c ∧ MathBuf.CoordInOptBox bounds c) ∧
    (∀ c : Coord, (b.cropBuffer bounds).ContainsCoord c →
      (b.cropBuffer bounds).backing = b.backing) := by
  suffices ∀ (offset : Nat) (xs : List (Option Int × Option Int)) (cur : BufferVal),
      offset + xs.length ≤ cur.rank →
      (∀ (k : Nat) (lo? hi? : Option Int), xs[k]? = some (lo?, hi?) →
        (lo?.isSome || hi?.isSome) = true → (cur.dim (offset + k)).stride ≠ 0) →
      (∀ c : Coord,
        (xs.zipIdx offset |>.foldl (fun acc ((lo?, hi?), d) =>
          if lo?.isSome || hi?.isSome then acc.cropDim d (lo?.getD (acc.dim d).min) (hi?.getD (acc.dim d).max)
          else acc) cur).ContainsCoord c ↔
        cur.ContainsCoord c ∧
          ∀ (k : Nat) (lo? hi? : Option Int), xs[k]? = some (lo?, hi?) →
            (∀ lo, lo? = some lo → lo ≤ c.getD (offset + k) 0) ∧
            (∀ hi, hi? = some hi → c.getD (offset + k) 0 ≤ hi)) ∧
      (∀ c : Coord,
        (xs.zipIdx offset |>.foldl (fun acc ((lo?, hi?), d) =>
          if lo?.isSome || hi?.isSome then acc.cropDim d (lo?.getD (acc.dim d).min) (hi?.getD (acc.dim d).max)
          else acc) cur).ContainsCoord c →
        (xs.zipIdx offset |>.foldl (fun acc ((lo?, hi?), d) =>
          if lo?.isSome || hi?.isSome then acc.cropDim d (lo?.getD (acc.dim d).min) (hi?.getD (acc.dim d).max)
          else acc) cur).backing = cur.backing) by
    simpa [BufferVal.cropBuffer, MathBuf.CoordInOptBox] using this 0 bounds b (by simpa using hLen) (by simpa using hStr)
  intro offset xs
  induction xs generalizing offset with
  | nil =>
    intro cur _ _
    exact ⟨fun c => by simp, fun _ _ => rfl⟩
  | cons hd rest ih =>
    intro cur hL hS
    rcases hd with ⟨lo?, hi?⟩
    simp only [List.zipIdx_cons, List.foldl_cons]
    have hOffLt : offset < cur.dims.length := by simp at hL; unfold BufferVal.rank at hL; omega
    set cur1 : BufferVal :=
      if lo?.isSome || hi?.isSome then cur.cropDim offset (lo?.getD (cur.dim offset).min) (hi?.getD (cur.dim offset).max)
      else cur
    have hRank1 : cur1.rank = cur.rank := by
      dsimp [cur1]; split
      · exact BufferVal.cropDim_rank _ _ _ _
      · rfl
    have hStrPres : ∀ (d : Nat), (cur1.dim d).stride = (cur.dim d).stride := by
      intro d
      dsimp [cur1]
      split
      · unfold BufferVal.cropDim BufferVal.dim
        simp only [hOffLt, ↓reduceDIte, List.getD_eq_getElem?_getD]
        by_cases hdo : d = offset
        · subst hdo; simp [List.getElem?_set_self hOffLt, List.getElem?_eq_getElem hOffLt]
        · rw [List.getElem?_set_ne (Ne.symm hdo)]
      · rfl
    have hIH := ih (offset + 1) cur1 (by simp at hL; rw [hRank1]; omega)
      (fun k l? h? hk hnt => by
        rw [hStrPres]
        have hEq : offset + 1 + k = offset + (k + 1) := by omega
        rw [hEq]; exact hS (k + 1) l? h? (by simpa using hk) hnt)
    have hStep1 : (∀ c : Coord, cur1.ContainsCoord c ↔
        cur.ContainsCoord c ∧
          (∀ lo, lo? = some lo → lo ≤ c.getD offset 0) ∧
          (∀ hi, hi? = some hi → c.getD offset 0 ≤ hi)) ∧
        (∀ c : Coord, cur1.ContainsCoord c → cur1.backing = cur.backing) := by
      by_cases hnt : (lo?.isSome || hi?.isSome) = true
      · have hStrOff : cur.dims[offset].stride ≠ 0 := by
          have := hS 0 lo? hi? rfl hnt
          simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOffLt] using this
        have hCur1Eq : cur1 = cur.cropDim offset (lo?.getD (cur.dim offset).min) (hi?.getD (cur.dim offset).max) := by
          simp [cur1, hnt]
        rw [hCur1Eq]
        refine ⟨fun c => ?_, fun c hc => cropDim_backing_eq_of_contains hOffLt hStrOff _ _ hc⟩
        rw [cropDim_containsCoord_iff hOffLt hStrOff]
        have hDimOff : cur.dim offset = cur.dims[offset] := by
          simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOffLt]
        rw [hDimOff]
        constructor
        · rintro ⟨hc, h1, h2⟩
          refine ⟨hc, fun lo hlo => by rw [hlo] at h1; exact h1, fun hi hhi => by rw [hhi] at h2; exact h2⟩
        · rintro ⟨hc, h1, h2⟩
          have hOld := hc offset cur.dims[offset] (List.getElem?_eq_getElem hOffLt)
          rcases hOld with hZ | ⟨hO1, hO2⟩
          · exact absurd hZ hStrOff
          · refine ⟨hc, ?_, ?_⟩
            · cases lo? with | none => exact hO1 | some lo => exact h1 lo rfl
            · cases hi? with | none => exact hO2 | some hi => exact h2 hi rfl
      · have hNone1 : lo? = none := by cases lo? <;> simp at hnt ⊢
        have hNone2 : hi? = none := by cases hi? <;> simp at hnt ⊢
        have hCur1Eq : cur1 = cur := by simp [cur1, hnt]
        rw [hCur1Eq, hNone1, hNone2]
        exact ⟨fun c => by simp, fun _ _ => rfl⟩
    constructor
    · intro c
      rw [hIH.1 c, hStep1.1 c]
      constructor
      · rintro ⟨⟨hc, h0a, h0b⟩, hrest⟩
        refine ⟨hc, fun k l? h? hk => ?_⟩
        cases k with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hk
          rcases hk with ⟨rfl, rfl⟩; simpa using And.intro h0a h0b
        | succ k' =>
          simp only [List.getElem?_cons_succ] at hk
          have hEq : offset + (k' + 1) = offset + 1 + k' := by omega
          rw [hEq]; exact hrest k' l? h? hk
      · rintro ⟨hc, hall⟩
        refine ⟨⟨hc, by simpa using hall 0 lo? hi? rfl⟩, fun k l? h? hk => ?_⟩
        have hEq : offset + 1 + k = offset + (k + 1) := by omega
        rw [hEq]; exact hall (k + 1) l? h? (by simpa using hk)
    · intro c hc
      have hc1 : cur1.ContainsCoord c := ((hIH.1 c).mp hc).1
      exact (hIH.2 c hc).trans (hStep1.2 c hc1)

theorem cropBuffer_readBuf_eq (h : Heap) {b : BufferVal}
    {bounds : List (Option Int × Option Int)}
    (hLen : bounds.length ≤ b.rank)
    (hStr : ∀ (d : Nat) (lo? hi? : Option Int), bounds[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (b.dim d).stride ≠ 0)
    {c : Coord} (hc : (b.cropBuffer bounds).ContainsCoord c) :
    h.readBuf (b.cropBuffer bounds) c = h.readBuf b c := by
  obtain ⟨hCont, hBack⟩ := cropBuffer_containsCoord_and_backing hLen hStr
  have hOrig : b.ContainsCoord c := ((hCont c).mp hc).1
  unfold Heap.readBuf
  rw [(containsCoord_iff _ _).mpr hc, (containsCoord_iff _ _).mpr hOrig]
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  unfold BufferVal.toAllocCoord
  rw [cropBuffer_coordMap, hBack c hc]

theorem injectiveStorage_cropBuffer {b : BufferVal} {allocDims : List DimVal}
    (hInj : InjectiveStorage b allocDims) (hNb : NonBroadcast b)
    (bounds : List (Option Int × Option Int)) (hLen : bounds.length ≤ b.rank) :
    InjectiveStorage (b.cropBuffer bounds) allocDims := by
  obtain ⟨hCont, _⟩ := cropBuffer_containsCoord_and_backing hLen (fun d _ _ hd _ => by
    have hlt : d < b.dims.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hd).1 hLen
    simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt] using hNb _ (List.getElem_mem hlt))
  intro c₁ c₂ h1 h2 hfold k hk
  rw [cropBuffer_rank] at hk
  unfold BufferVal.toAllocCoord at hfold
  rw [cropBuffer_coordMap] at hfold
  exact hInj c₁ c₂ ((hCont c₁).mp h1).1 ((hCont c₂).mp h2).1 hfold k hk

theorem cropDim_dim_props (b : BufferVal) (d : Nat) (lo hi : Int) (i : Nat) :
    ((b.cropDim d lo hi).dims[i]?).map (·.stride) = (b.dims[i]?).map (·.stride) ∧
    ((b.cropDim d lo hi).dims[i]?).map (·.foldFactor) = (b.dims[i]?).map (·.foldFactor) ∧
    (∀ dv dv', b.dims[i]? = some dv → (b.cropDim d lo hi).dims[i]? = some dv' →
      dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent) ∧
    (i = d → ∀ dv', (b.cropDim d lo hi).dims[i]? = some dv' → lo ≤ dv'.min ∧ dv'.max ≤ hi) := by
  unfold BufferVal.cropDim
  split
  · rename_i hd
    dsimp only
    have hNew : ∀ (hEq : i = d), (b.dims.set d ⟨max lo b.dims[d].min, min hi b.dims[d].max, b.dims[d].stride, b.dims[d].foldFactor⟩)[i]? =
        some ⟨max lo b.dims[d].min, min hi b.dims[d].max, b.dims[d].stride, b.dims[d].foldFactor⟩ := by
      intro hEq; subst hEq; simp [List.getElem?_set_self hd]
    by_cases hid : i = d
    · subst hid
      have hSet := hNew rfl
      have hOrig : b.dims[i]? = some b.dims[i] := List.getElem?_eq_getElem hd
      refine ⟨by rw [hSet, hOrig]; rfl, by rw [hSet, hOrig]; rfl, ?_, ?_⟩
      · intro dv dv' h1 h2
        rw [hOrig, Option.some.injEq] at h1; subst dv
        rw [hSet, Option.some.injEq] at h2; subst dv'
        refine ⟨le_max_right _ _, min_le_right _ _, ?_⟩
        simp only [DimVal.extent]; split <;> split <;> omega
      · intro _ dv' h2
        rw [hSet, Option.some.injEq] at h2; subst dv'
        exact ⟨le_max_left _ _, min_le_left _ _⟩
    · have hSet : (b.dims.set d ⟨max lo b.dims[d].min, min hi b.dims[d].max, b.dims[d].stride, b.dims[d].foldFactor⟩)[i]? = b.dims[i]? :=
        List.getElem?_set_ne (Ne.symm hid)
      refine ⟨by rw [hSet], by rw [hSet], ?_, fun hEq => absurd hEq hid⟩
      intro dv dv' h1 h2
      rw [hSet, h1, Option.some.injEq] at h2; subst dv'
      exact ⟨le_refl _, le_refl _, le_refl _⟩
  · rename_i hnd
    refine ⟨rfl, rfl, fun dv dv' h1 h2 => by rw [h1, Option.some.injEq] at h2; subst dv'; exact ⟨le_refl _, le_refl _, le_refl _⟩,
      fun hEq dv' h2 => by subst hEq; have := (List.getElem?_eq_some_iff.mp h2).1; omega⟩

theorem cropBuffer_dim_props (b : BufferVal) (bounds : List (Option Int × Option Int)) (i : Nat) :
    ((b.cropBuffer bounds).dims[i]?).map (·.stride) = (b.dims[i]?).map (·.stride) ∧
    ((b.cropBuffer bounds).dims[i]?).map (·.foldFactor) = (b.dims[i]?).map (·.foldFactor) ∧
    (∀ dv dv', b.dims[i]? = some dv → (b.cropBuffer bounds).dims[i]? = some dv' →
      dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent) ∧
    (∀ lo? hi? dv', bounds[i]? = some (lo?, hi?) → (b.cropBuffer bounds).dims[i]? = some dv' →
      (∀ lo, lo? = some lo → lo ≤ dv'.min) ∧ (∀ hi, hi? = some hi → dv'.max ≤ hi)) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (offset : Nat) (bs : List (Option Int × Option Int)) (cur : BufferVal),
      let res := (bs.zipIdx offset).foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max)
        else c) cur
      (res.dims[i]?).map (·.stride) = (cur.dims[i]?).map (·.stride) ∧
      (res.dims[i]?).map (·.foldFactor) = (cur.dims[i]?).map (·.foldFactor) ∧
      (∀ dv dv', cur.dims[i]? = some dv → res.dims[i]? = some dv' →
        dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent) ∧
      (∀ k lo? hi? dv', i = offset + k → bs[k]? = some (lo?, hi?) → res.dims[i]? = some dv' →
        (∀ lo, lo? = some lo → lo ≤ dv'.min) ∧ (∀ hi, hi? = some hi → dv'.max ≤ hi)) by
    have h := this 0 bounds b
    exact ⟨h.1, h.2.1, h.2.2.1, fun lo? hi? dv' hget hres => h.2.2.2 i lo? hi? dv' (by omega) hget hres⟩
  intro offset bs
  induction bs generalizing offset with
  | nil =>
    intro cur
    refine ⟨rfl, rfl, fun dv dv' h1 h2 => by simp only [List.zipIdx_nil, List.foldl_nil] at h2; rw [h1, Option.some.injEq] at h2; subst dv'; exact ⟨le_refl _, le_refl _, le_refl _⟩,
      fun _ _ _ _ _ hget => by simp at hget⟩
  | cons p rest ih =>
    intro cur
    rcases p with ⟨lo?, hi?⟩
    dsimp only
    rw [List.zipIdx_cons, List.foldl_cons]
    set cur1 := if lo?.isSome || hi?.isSome then
      cur.cropDim offset (lo?.getD (cur.dim offset).min) (hi?.getD (cur.dim offset).max) else cur
    have hStep : (cur1.dims[i]?).map (·.stride) = (cur.dims[i]?).map (·.stride) ∧
        (cur1.dims[i]?).map (·.foldFactor) = (cur.dims[i]?).map (·.foldFactor) ∧
        (∀ dv dv', cur.dims[i]? = some dv → cur1.dims[i]? = some dv' →
          dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent) ∧
        (i = offset → ∀ dv', cur1.dims[i]? = some dv' →
          (∀ lo, lo? = some lo → lo ≤ dv'.min) ∧ (∀ hi, hi? = some hi → dv'.max ≤ hi)) := by
      dsimp only [cur1]
      split
      · obtain ⟨hS, hF, hM, hB⟩ := cropDim_dim_props cur offset (lo?.getD (cur.dim offset).min) (hi?.getD (cur.dim offset).max) i
        refine ⟨hS, hF, hM, fun hEq dv' hdv' => ?_⟩
        obtain ⟨hL, hH⟩ := hB hEq dv' hdv'
        exact ⟨fun lo hlo => by simpa [hlo] using hL, fun hi hhi => by simpa [hhi] using hH⟩
      · rename_i hNot
        refine ⟨rfl, rfl, fun dv dv' h1 h2 => by rw [h1, Option.some.injEq] at h2; subst dv'; exact ⟨le_refl _, le_refl _, le_refl _⟩,
          fun _ _ _ => ⟨fun lo hlo => by simp [hlo] at hNot, fun hi hhi => by simp [hhi] at hNot⟩⟩
    obtain ⟨hIS, hIF, hIM, hIB⟩ := ih (offset + 1) cur1
    refine ⟨hIS.trans hStep.1, hIF.trans hStep.2.1, ?_, ?_⟩
    · intro dv dv' h1 h2
      have hLenEq : cur1.dims.length = cur.dims.length := by
        dsimp only [cur1]; split_ifs
        · exact BufferVal.cropDim_rank _ _ _ _
        · rfl
      have hiCur : i < cur.dims.length := (List.getElem?_eq_some_iff.mp h1).1
      have hiCur1 : i < cur1.dims.length := by omega
      obtain ⟨hA1, hA2, hA3⟩ := hStep.2.2.1 dv cur1.dims[i] h1 (List.getElem?_eq_getElem hiCur1)
      obtain ⟨hB1, hB2, hB3⟩ := hIM cur1.dims[i] dv' (List.getElem?_eq_getElem hiCur1) h2
      exact ⟨le_trans hA1 hB1, le_trans hB2 hA2, le_trans hB3 hA3⟩
    · intro k l? h? dv' hEq hget hres
      cases k with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hget
        rcases hget with ⟨rfl, rfl⟩
        have hLenEq2 : ((rest.zipIdx (offset + 1)).foldl (fun c ((lo?, hi?), d) =>
            if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max) else c) cur1).dims.length =
            cur1.dims.length := by
          have : ∀ (ps : List ((Option Int × Option Int) × Nat)) (c : BufferVal),
              (ps.foldl (fun c ((lo?, hi?), d) =>
                if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max) else c) c).dims.length =
              c.dims.length := by
            intro ps; induction ps with
            | nil => intro _; rfl
            | cons q qr ihq =>
              intro c; rw [List.foldl_cons, ihq]; rcases q with ⟨⟨_, _⟩, _⟩; dsimp only; split_ifs
              · exact BufferVal.cropDim_rank _ _ _ _
              · rfl
          exact this _ cur1
        have hiRes : i < cur1.dims.length := by
          have h1 := (List.getElem?_eq_some_iff.mp hres).1
          rw [hLenEq2] at h1; exact h1
        obtain ⟨hL1, hH1⟩ := hStep.2.2.2 (by omega) cur1.dims[i] (List.getElem?_eq_getElem hiRes)
        obtain ⟨hM1, hM2, _⟩ := hIM cur1.dims[i] dv' (List.getElem?_eq_getElem hiRes) hres
        exact ⟨fun lo hlo => le_trans (hL1 lo hlo) hM1, fun hi hhi => le_trans hM2 (hH1 hi hhi)⟩
      | succ k' =>
        simp only [List.getElem?_cons_succ] at hget
        exact hIB k' l? h? dv' (by omega) hget hres

/-! ### `sliceDim` and `sliceBuffer` Lemmas -/

/-- Insert `v` at index `d` of coordinate `c` (padding shorter `c` with `0` up to `d`). -/
def insertCoordAt (d : Nat) (v : Int) (c : Coord) : Coord :=
  (List.range d).map (fun i => c.getD i 0) ++ [v] ++ c.drop d

theorem insertCoordAt_getD_lt {d i : Nat} (hi : i < d) (v : Int) (c : Coord) :
    (insertCoordAt d v c).getD i 0 = c.getD i 0 := by
  unfold insertCoordAt
  rw [List.getD_eq_getElem?_getD, List.append_assoc, List.getElem?_append_left (by simp [hi])]
  simp [List.getElem?_range hi]

theorem insertCoordAt_getD_eq (d : Nat) (v : Int) (c : Coord) :
    (insertCoordAt d v c).getD d 0 = v := by
  unfold insertCoordAt
  rw [List.getD_eq_getElem?_getD, List.append_assoc, List.getElem?_append_right (by simp)]
  simp

theorem insertCoordAt_getD_gt {d i : Nat} (hi : d < i) (v : Int) (c : Coord) :
    (insertCoordAt d v c).getD i 0 = c.getD (i - 1) 0 := by
  unfold insertCoordAt
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD]
  have h1 : ((List.range d).map (fun j => c.getD j 0) ++ [v]).length = d + 1 := by simp
  rw [List.getElem?_append_right (by omega), h1, List.getElem?_drop]
  have hEq : d + (i - (d + 1)) = i - 1 := by omega
  rw [hEq]

theorem axisExpr_sliceDim_eval (ae : AxisExpr) (d : Nat) (atVal : Int) (c : Coord) :
    (ae.sliceDim d atVal).eval c = ae.eval (insertCoordAt d atVal c) := by
  unfold AxisExpr.sliceDim AxisExpr.eval
  suffices ∀ (ts : List (Nat × Int)) (init : AxisExpr),
      let res := ts.foldl (fun acc (k, s) =>
        if k == d then { acc with offset := acc.offset + s * atVal }
        else if k > d then { acc with terms := acc.terms ++ [(k - 1, s)] }
        else { acc with terms := acc.terms ++ [(k, s)] }) init
      res.offset + res.terms.foldl (fun acc (j, s) => acc + s * c.getD j 0) 0 =
        (init.offset + init.terms.foldl (fun acc (j, s) => acc + s * c.getD j 0) 0) +
        ts.foldl (fun acc (k, s) => acc + s * (insertCoordAt d atVal c).getD k 0) 0 by
    have h0 := this ae.terms ⟨ae.offset, []⟩
    simpa using h0
  have hFoldAdd : ∀ (xs : List (Nat × Int)) (a b : Int),
      xs.foldl (fun acc (j, s) => acc + s * c.getD j 0) (a + b) =
      a + xs.foldl (fun acc (j, s) => acc + s * c.getD j 0) b := by
    intro xs
    induction xs with
    | nil => intro _ _; rfl
    | cons p rest ih =>
      intro a b; rcases p with ⟨j, s⟩
      simp only [List.foldl_cons, Int.add_assoc]
      exact ih a (b + s * c.getD j 0)
  have hFoldAddIns : ∀ (xs : List (Nat × Int)) (a b : Int),
      xs.foldl (fun acc (k, s) => acc + s * (insertCoordAt d atVal c).getD k 0) (a + b) =
      a + xs.foldl (fun acc (k, s) => acc + s * (insertCoordAt d atVal c).getD k 0) b := by
    intro xs
    induction xs with
    | nil => intro _ _; rfl
    | cons p rest ih =>
      intro a b; rcases p with ⟨k, s⟩
      simp only [List.foldl_cons, Int.add_assoc]
      exact ih a (b + s * (insertCoordAt d atVal c).getD k 0)
  intro ts
  induction ts with
  | nil => intro init; simp
  | cons p rest ih =>
    intro init
    rcases p with ⟨k, s⟩
    simp only [List.foldl_cons]
    by_cases hkd : k = d
    · subst hkd
      simp only [beq_self_eq_true, ↓reduceIte]
      rw [ih, insertCoordAt_getD_eq]
      have h1 := hFoldAddIns rest (s * atVal) 0
      simp only [Int.zero_add, Int.add_zero] at h1 ⊢
      rw [h1]; omega
    · have hne : (k == d) = false := beq_false_of_ne hkd
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      by_cases hgt : k > d
      · simp only [hgt, ↓reduceIte]
        rw [ih, List.foldl_append, List.foldl_cons, List.foldl_nil, insertCoordAt_getD_gt hgt]
        have h1 := hFoldAddIns rest (s * c.getD (k - 1) 0) 0
        simp only [Int.zero_add, Int.add_zero] at h1 ⊢
        rw [h1]; omega
      · simp only [hgt, ↓reduceIte]
        have hlt : k < d := by omega
        rw [ih, List.foldl_append, List.foldl_cons, List.foldl_nil, insertCoordAt_getD_lt hlt]
        have h1 := hFoldAddIns rest (s * c.getD k 0) 0
        simp only [Int.zero_add, Int.add_zero] at h1 ⊢
        rw [h1]; omega

theorem sliceDim_toAllocCoord {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (atVal : Int) (c : Coord) :
    (b.sliceDim d atVal).toAllocCoord c = b.toAllocCoord (insertCoordAt d atVal c) := by
  unfold BufferVal.sliceDim BufferVal.toAllocCoord CoordMap.sliceDim CoordMap.eval
  simp only [hd, ↓reduceDIte, List.map_map]
  apply List.map_congr_left
  intro ae _
  exact axisExpr_sliceDim_eval ae d atVal c

theorem coordMapInRange_sliceDim {b : BufferVal} (hr : CoordMapInRange b)
    {d : Nat} (hd : d < b.dims.length) (atVal : Int) :
    CoordMapInRange (b.sliceDim d atVal) := by
  unfold CoordMapInRange BufferVal.sliceDim BufferVal.rank
  simp only [hd, ↓reduceDIte, List.length_eraseIdx_of_lt hd, CoordMap.sliceDim, List.mem_map]
  rintro _ ⟨ae, hae, rfl⟩ p hp
  have hTerms : ∀ (ts : List (Nat × Int)) (init : AxisExpr),
      (∀ q ∈ init.terms, q.1 < b.dims.length - 1) →
      (∀ q ∈ ts, q.1 < b.dims.length) →
      ∀ q ∈ (ts.foldl (fun acc (k, s) =>
        if k == d then { acc with offset := acc.offset + s * atVal }
        else if k > d then { acc with terms := acc.terms ++ [(k - 1, s)] }
        else { acc with terms := acc.terms ++ [(k, s)] }) init).terms,
        q.1 < b.dims.length - 1 := by
    intro ts
    induction ts with
    | nil => intro init hi _; exact hi
    | cons r rest ih =>
      intro init hi hts
      rcases r with ⟨k, s⟩
      simp only [List.foldl_cons]
      have hk := hts (k, s) List.mem_cons_self
      have hrest := fun q hq => hts q (List.mem_cons_of_mem _ hq)
      by_cases hkd : k = d
      · subst hkd; simp only [beq_self_eq_true, ↓reduceIte]; exact ih { init with offset := init.offset + s * atVal } hi hrest
      · have hne : (k == d) = false := beq_false_of_ne hkd
        simp only [hne, Bool.false_eq_true, ↓reduceIte]
        by_cases hgt : k > d
        · simp only [hgt, ↓reduceIte]
          apply ih _ _ hrest
          intro q hq
          rcases List.mem_append.mp hq with h1 | h2
          · exact hi q h1
          · simp only [List.mem_singleton] at h2; subst h2; dsimp only at hk ⊢; omega
        · simp only [hgt, ↓reduceIte]
          apply ih _ _ hrest
          intro q hq
          rcases List.mem_append.mp hq with h1 | h2
          · exact hi q h1
          · simp only [List.mem_singleton] at h2; subst h2; dsimp only at hk ⊢; omega
  exact hTerms ae.terms ⟨ae.offset, []⟩ (by simp) (fun q hq => hr ae hae q hq) p hp

theorem sliceDim_nonBroadcast {b : BufferVal} (hNb : NonBroadcast b) (d : Nat) (atVal : Int) :
    NonBroadcast (b.sliceDim d atVal) := by
  unfold BufferVal.sliceDim NonBroadcast
  split
  · intro dv hdv
    exact hNb dv (List.mem_of_mem_eraseIdx hdv)
  · exact hNb

theorem sliceDim_backing_cases (b : BufferVal) (d : Nat) (atVal : Int) :
    (b.sliceDim d atVal).backing = b.backing ∨ (b.sliceDim d atVal).backing = .none := by
  unfold BufferVal.sliceDim
  split
  · dsimp only; split <;> simp
  · exact Or.inl rfl

theorem sliceDim_containsCoord_iff {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (atVal : Int) (c : Coord) :
    (b.sliceDim d atVal).ContainsCoord c ∧ (b.dims[d].Contains atVal) ↔
      b.ContainsCoord (insertCoordAt d atVal c) := by
  unfold BufferVal.sliceDim BufferVal.ContainsCoord
  simp only [hd, ↓reduceDIte]
  constructor
  · rintro ⟨hc, hat⟩ i dv hi
    by_cases hlt : i < d
    · have hget : (b.dims.eraseIdx d)[i]? = some dv := by
        rw [List.getElem?_eraseIdx_of_lt hlt]; exact hi
      rw [insertCoordAt_getD_lt hlt]
      exact hc i dv hget
    · by_cases heq : i = d
      · subst heq
        rw [List.getElem?_eq_getElem hd, Option.some.injEq] at hi; subst hi
        rw [insertCoordAt_getD_eq]; exact hat
      · have hgt : d < i := by omega
        have hget : (b.dims.eraseIdx d)[i - 1]? = some dv := by
          rw [List.getElem?_eraseIdx_of_ge (by omega)]
          have hEq : i - 1 + 1 = i := by omega
          rw [hEq]; exact hi
        rw [insertCoordAt_getD_gt hgt]
        exact hc (i - 1) dv hget
  · intro hc
    refine ⟨fun i dv hi => ?_, ?_⟩
    · by_cases hlt : i < d
      · rw [List.getElem?_eraseIdx_of_lt hlt] at hi
        rw [← insertCoordAt_getD_lt hlt atVal c]; exact hc i dv hi
      · rw [List.getElem?_eraseIdx_of_ge (by omega)] at hi
        have hgt : d < i + 1 := by omega
        have hEq := insertCoordAt_getD_gt hgt atVal c
        simp only [Nat.add_sub_cancel] at hEq
        rw [← hEq]; exact hc (i + 1) dv hi
    · rw [← insertCoordAt_getD_eq d atVal c]
      exact hc d b.dims[d] (List.getElem?_eq_getElem hd)

theorem sliceDim_backing_eq_iff {b : BufferVal} {d : Nat} (hd : d < b.dims.length) (atVal : Int) :
    (b.sliceDim d atVal).backing = (if b.dims[d].contains atVal then b.backing else .none) := by
  unfold BufferVal.sliceDim; simp [hd]

/-- Re-insert sliced coordinate values `vals` into an unsliced coordinate `cSlice`,
    the exact right-inverse of `dropSlicedCoords`. -/
def insertSlicedCoords : List (Option Int) → Coord → Coord
  | [], c => c
  | some v :: rest, c => v :: insertSlicedCoords rest c
  | none :: rest, [] => 0 :: insertSlicedCoords rest []
  | none :: rest, x :: xs => x :: insertSlicedCoords rest xs

theorem insertSlicedCoords_cons_none (rest : List (Option Int)) (c : Coord) :
    insertSlicedCoords (none :: rest) c = c.getD 0 0 :: insertSlicedCoords rest c.tail := by
  cases c <;> rfl

theorem insertSlicedCoords_getD_some : ∀ (vals : List (Option Int)) (c : Coord) (d : Nat) (v : Int),
    vals[d]? = some (some v) → (insertSlicedCoords vals c).getD d 0 = v
  | [], _, _, _, h => by simp at h
  | some w :: rest, c, 0, v, h => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h; subst h; rfl
  | none :: rest, _, 0, _, h => by simp at h
  | some _ :: rest, c, d + 1, v, h => by
    simp only [List.getElem?_cons_succ] at h
    exact insertSlicedCoords_getD_some rest c d v h
  | none :: rest, c, d + 1, v, h => by
    simp only [List.getElem?_cons_succ] at h
    rw [insertSlicedCoords_cons_none]
    exact insertSlicedCoords_getD_some rest c.tail d v h

theorem insertSlicedCoords_nil_eq (c : Coord) : insertSlicedCoords [] c = c := rfl

theorem insertCoordAt_zero (v : Int) (c : Coord) :
    insertCoordAt 0 v c = v :: c := by
  simp [insertCoordAt]

theorem insertCoordAt_succ (d : Nat) (v : Int) (x : Int) (xs : Coord) :
    insertCoordAt (d + 1) v (x :: xs) = x :: insertCoordAt d v xs := by
  apply List.ext_getElem
  · simp [insertCoordAt]; omega
  · intro i h1 h2
    have hL : (insertCoordAt (d + 1) v (x :: xs))[i] = (insertCoordAt (d + 1) v (x :: xs)).getD i 0 := by
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h1]
    have hR : (x :: insertCoordAt d v xs)[i] = (x :: insertCoordAt d v xs).getD i 0 := by
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2]
    rw [hL, hR]
    cases i with
    | zero => rw [insertCoordAt_getD_lt (Nat.succ_pos d)]; rfl
    | succ i' =>
      have hTailR : (x :: insertCoordAt d v xs).getD (i' + 1) 0 = (insertCoordAt d v xs).getD i' 0 := rfl
      rw [hTailR]
      by_cases hlt : i' < d
      · rw [insertCoordAt_getD_lt (Nat.succ_lt_succ hlt), insertCoordAt_getD_lt hlt]; rfl
      · by_cases heq : i' = d
        · subst heq; rw [insertCoordAt_getD_eq, insertCoordAt_getD_eq]
        · have hgt : d < i' := by omega
          rw [insertCoordAt_getD_gt (Nat.succ_lt_succ hgt), insertCoordAt_getD_gt hgt]
          cases i' with | zero => omega | succ k => rfl

/-- Exact bridge between `sliceBuffer` and `insertSlicedCoords`! -/
theorem sliceBuffer_props {b : BufferVal} {vals : List (Option Int)}
    (hLen : vals.length ≤ b.rank) :
    CoordMapInRange b →
    CoordMapInRange (b.sliceBuffer vals) ∧
    (NonBroadcast b → NonBroadcast (b.sliceBuffer vals)) ∧
    ((b.sliceBuffer vals).backing =
      if (vals.zipIdx).all (fun (v?, d) => match v? with | some v => (b.dim d).contains v | none => true)
      then b.backing else .none) ∧
    (∀ c : Coord,
      (b.sliceBuffer vals).toAllocCoord c = b.toAllocCoord (insertSlicedCoords vals c)) ∧
    (∀ c : Coord,
      ((b.sliceBuffer vals).ContainsCoord c ∧
        ∀ d v, vals[d]? = some (some v) → (b.dim d).Contains v) ↔
      b.ContainsCoord (insertSlicedCoords vals c)) := by
  -- Prove by induction on `vals` using a helper that peels the LAST index first (matching `reverse`!).
  intro hCM
  suffices ∀ (n : Nat) (vs : List (Option Int)) (b0 : BufferVal),
      vs.length = n → vs.length ≤ b0.rank → CoordMapInRange b0 →
      CoordMapInRange (b0.sliceBuffer vs) ∧
      (NonBroadcast b0 → NonBroadcast (b0.sliceBuffer vs)) ∧
      ((b0.sliceBuffer vs).backing =
        if (vs.zipIdx).all (fun (v?, d) => match v? with | some v => (b0.dim d).contains v | none => true)
        then b0.backing else .none) ∧
      (∀ c : Coord,
        (b0.sliceBuffer vs).toAllocCoord c = b0.toAllocCoord (insertSlicedCoords vs c)) ∧
      (∀ c : Coord,
        ((b0.sliceBuffer vs).ContainsCoord c ∧
          ∀ d v, vs[d]? = some (some v) → (b0.dim d).Contains v) ↔
        b0.ContainsCoord (insertSlicedCoords vs c)) from
    this vals.length vals b rfl hLen hCM
  intro n
  induction n with
  | zero =>
    intro vs b0 hlen _ hcm
    cases vs with
    | cons _ _ => simp at hlen
    | nil =>
      refine ⟨hcm, id, by simp [BufferVal.sliceBuffer], fun c => rfl, fun c => by simp [BufferVal.sliceBuffer, insertSlicedCoords]⟩
  | succ n' ih =>
    intro vs b0 hlen hle hcm
    -- Split `vs = init ++ [last]`!
    have hNe : vs ≠ [] := by intro h; subst h; simp at hlen
    obtain ⟨init, last, rfl⟩ : ∃ init last, vs = init ++ [last] := by
      rcases List.eq_nil_or_concat vs with rfl | ⟨init, last, h⟩
      · exact absurd rfl hNe
      · exact ⟨init, last, by simpa [List.concat_eq_append] using h⟩
    have hInitLen : init.length = n' := by simp at hlen; omega
    have hLastLt : init.length < b0.dims.length := by
      simp only [List.length_append, List.length_singleton] at hle
      unfold BufferVal.rank at hle; omega
    have hZipRev : ((init ++ [last]).zipIdx).reverse = (last, init.length) :: (init.zipIdx).reverse := by
      rw [List.zipIdx_append, List.reverse_append]
      simp
    set b1 : BufferVal := Option.casesOn last b0 (fun v => b0.sliceDim init.length v)
    have hSliceStep : b0.sliceBuffer (init ++ [last]) = b1.sliceBuffer init := by
      dsimp only [b1]
      cases last <;> simp [BufferVal.sliceBuffer, hZipRev]
    have hCM1 : CoordMapInRange b1 := by
      cases last with
      | none => exact hcm
      | some v => exact coordMapInRange_sliceDim hcm hLastLt v
    have hRank1 : init.length ≤ b1.rank := by
      cases last with
      | none =>
        change init.length ≤ b0.dims.length; omega
      | some v =>
        dsimp only [b1, BufferVal.sliceDim, BufferVal.rank]
        simp only [hLastLt, ↓reduceDIte, List.length_eraseIdx_of_lt hLastLt]
        omega
    obtain ⟨hCMf, hNBf, hBackf, hMapf, hContf⟩ := ih init b1 hInitLen hRank1 hCM1
    rw [hSliceStep]
    -- Helper: `b1.dim d = b0.dim d` for `d < init.length`!
    have hDim1 : ∀ d < init.length, b1.dim d = b0.dim d := by
      intro d hd
      cases last with
      | none => rfl
      | some v =>
        dsimp only [b1, BufferVal.sliceDim, BufferVal.dim]
        simp only [hLastLt, ↓reduceDIte, List.getD_eq_getElem?_getD, List.getElem?_eraseIdx_of_lt hd]
    -- Helper 1: exact list equality for `last = some v`.
    have hInsSome : ∀ (xs : List (Option Int)) (v : Int) (c : Coord),
        insertSlicedCoords (xs ++ [some v]) c = insertCoordAt xs.length v (insertSlicedCoords xs c) := by
      intro xs
      induction xs with
      | nil => intro v c; simp [insertSlicedCoords, insertCoordAt_zero]
      | cons a rest ihr =>
        intro v c
        cases a with
        | some w =>
          simp only [List.cons_append, insertSlicedCoords, List.length_cons]
          rw [ihr v c, insertCoordAt_succ]
        | none =>
          simp only [List.cons_append, insertSlicedCoords_cons_none, List.length_cons]
          rw [ihr v c.tail, insertCoordAt_succ]
    -- Helper 2: exact coordinate-wise equality for `last = none`.
    have hInsNone : ∀ (xs : List (Option Int)) (c : Coord) (i : Nat),
        (insertSlicedCoords (xs ++ [none]) c).getD i 0 = (insertSlicedCoords xs c).getD i 0 := by
      intro xs
      induction xs with
      | nil =>
        intro c i
        cases c with
        | nil => cases i <;> rfl
        | cons x rest => rfl
      | cons a rest ihr =>
        intro c i
        cases a with
        | some w =>
          simp only [List.cons_append, insertSlicedCoords]
          cases i with
          | zero => rfl
          | succ i' => exact ihr c i'
        | none =>
          simp only [List.cons_append, insertSlicedCoords_cons_none]
          cases i with
          | zero => rfl
          | succ i' => exact ihr c.tail i'
    refine ⟨hCMf, fun hnb => hNBf (by cases last with | none => exact hnb | some v => exact sliceDim_nonBroadcast hnb _ v), ?_, ?_, ?_⟩
    · rw [hBackf]
      rw [List.zipIdx_append, List.all_append]
      have hAllInit : (init.zipIdx).all (fun (v?, d) => match v? with | some v => (b1.dim d).contains v | none => true) =
          (init.zipIdx).all (fun (v?, d) => match v? with | some v => (b0.dim d).contains v | none => true) := by
        apply Bool.eq_iff_iff.mpr
        simp only [List.all_eq_true, Prod.forall]
        constructor <;> intro hall v? d hmem
        · have hd : d < init.length := by
            obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hmem
            have hk' : k < init.length := by simpa using hk
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hget; omega
          rw [← hDim1 d hd]; exact hall v? d hmem
        · have hd : d < init.length := by
            obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hmem
            have hk' : k < init.length := by simpa using hk
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hget; omega
          rw [hDim1 d hd]; exact hall v? d hmem
      rw [hAllInit]
      rcases (show last = none ∨ ∃ v, last = some v by cases last <;> simp) with hlast | ⟨v, hlast⟩
      · have hb1Eq : b1 = b0 := by simp [b1, hlast]
        rw [hb1Eq, hlast]
        simp only [List.zipIdx_cons, List.zipIdx_nil, List.all_cons, List.all_nil, Bool.and_true]
      · have hb1Eq : b1 = b0.sliceDim init.length v := by simp [b1, hlast]
        rw [hb1Eq, hlast, sliceDim_backing_eq_iff hLastLt v]
        have hDimL : b0.dim init.length = b0.dims[init.length] := by
          simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hLastLt]
        simp only [List.zipIdx_cons, List.zipIdx_nil, Nat.zero_add, List.all_cons, List.all_nil,
          Bool.and_true, hDimL]
        cases h1 : (init.zipIdx).all (fun (v?, d) => match v? with | some v => (b0.dim d).contains v | none => true) <;>
          cases h2 : b0.dims[init.length].contains v <;> simp
    · intro c
      rw [hMapf c]
      rcases (show last = none ∨ ∃ v, last = some v by cases last <;> simp) with hlast | ⟨v, hlast⟩
      · have hb1Eq : b1 = b0 := by simp [b1, hlast]
        rw [hb1Eq, hlast]
        exact toAllocCoord_congr hcm (fun d _ => (hInsNone init c d).symm)
      · have hb1Eq : b1 = b0.sliceDim init.length v := by simp [b1, hlast]
        rw [hb1Eq, hlast, sliceDim_toAllocCoord hLastLt v, hInsSome init v c]
    · intro c
      rcases (show last = none ∨ ∃ v, last = some v by cases last <;> simp) with hlast | ⟨v, hlast⟩
      · have hb1Eq : b1 = b0 := by simp [b1, hlast]
        have h1 := hContf c
        rw [hb1Eq] at h1 ⊢
        rw [hlast]
        have hEqC : b0.ContainsCoord (insertSlicedCoords (init ++ [none]) c) ↔
            b0.ContainsCoord (insertSlicedCoords init c) :=
          ContainsCoord_congr b0 (fun d _ => hInsNone init c d)
        rw [hEqC, ← h1]
        constructor
        · rintro ⟨hc, hall⟩
          refine ⟨hc, fun d v hd => hall d v (by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]; exact hd)⟩
        · rintro ⟨hc, hall⟩
          refine ⟨hc, fun d v hd => ?_⟩
          by_cases hlt : d < init.length
          · rw [List.getElem?_append_left hlt] at hd; exact hall d v hd
          · rw [List.getElem?_append_right (by omega)] at hd
            cases hsub : d - init.length with
            | zero => simp [hsub] at hd
            | succ _ => simp [hsub] at hd
      · have hb1Eq : b1 = b0.sliceDim init.length v := by simp [b1, hlast]
        have h1 := hContf c
        rw [hb1Eq] at h1 ⊢
        rw [hlast, hInsSome init v c]
        rw [← sliceDim_containsCoord_iff hLastLt v, ← h1]
        have hDimL : b0.dim init.length = b0.dims[init.length] := by
          simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hLastLt]
        constructor
        · rintro ⟨hc, hall⟩
          refine ⟨⟨hc, fun d w hd => ?_⟩, ?_⟩
          · have hlt : d < init.length := (List.getElem?_eq_some_iff.mp hd).1
            have hD : (b0.sliceDim init.length v).dim d = b0.dim d := hb1Eq ▸ hDim1 d hlt
            rw [hD]; exact hall d w (by rw [List.getElem?_append_left hlt]; exact hd)
          · rw [← hDimL]; exact hall init.length v (by simp)
        · rintro ⟨⟨hc, hall⟩, hv⟩
          refine ⟨hc, fun d w hd => ?_⟩
          by_cases hlt : d < init.length
          · rw [List.getElem?_append_left hlt] at hd
            have hD : (b0.sliceDim init.length v).dim d = b0.dim d := hb1Eq ▸ hDim1 d hlt
            rw [← hD]; exact hall d w hd
          · rw [List.getElem?_append_right (by omega)] at hd
            cases hsub : d - init.length with
            | zero =>
              have hEqD : d = init.length := by omega
              subst hEqD
              simp only [hsub, List.getElem?_cons_zero, Option.some.injEq] at hd; subst hd
              rw [hDimL]; exact hv
            | succ _ => simp [hsub] at hd

theorem injectiveStorage_sliceBuffer {b : BufferVal} {allocDims : List DimVal}
    {vals : List (Option Int)} (hLen : vals.length ≤ b.rank)
    (hCM : CoordMapInRange b) (hInj : InjectiveStorage b allocDims)
    (hSliceOk : ∀ d v, vals[d]? = some (some v) → (b.dim d).Contains v) :
    InjectiveStorage (b.sliceBuffer vals) allocDims := by
  obtain ⟨_, _, _, hMap, hCont⟩ := sliceBuffer_props hLen hCM
  -- Helper: `insertSlicedCoords` is injective on coordinates `< (b.sliceBuffer vals).rank`!
  have hRankS : (b.sliceBuffer vals).rank = b.rank - (vals.filter Option.isSome).length := by
    suffices ∀ (n : Nat) (vs : List (Option Int)) (b0 : BufferVal), vs.length = n → vs.length ≤ b0.rank →
        (b0.sliceBuffer vs).rank = b0.rank - (vs.filter Option.isSome).length from this vals.length vals b rfl hLen
    intro n
    induction n with
    | zero =>
      intro vs b0 hlen _; cases vs with | cons _ _ => simp at hlen | nil => simp [BufferVal.sliceBuffer]
    | succ n' ih =>
      intro vs b0 hlen hle
      have hNe : vs ≠ [] := by intro h; subst h; simp at hlen
      obtain ⟨init, last, rfl⟩ : ∃ init last, vs = init ++ [last] := by
        rcases List.eq_nil_or_concat vs with rfl | ⟨init, last, h⟩
        · exact absurd rfl hNe
        · exact ⟨init, last, by simpa [List.concat_eq_append] using h⟩
      have hInitLen : init.length = n' := by simp at hlen; omega
      have hLastLt : init.length < b0.dims.length := by
        simp only [List.length_append, List.length_singleton] at hle
        unfold BufferVal.rank at hle; omega
      have hZipRev : ((init ++ [last]).zipIdx).reverse = (last, init.length) :: (init.zipIdx).reverse := by
        rw [List.zipIdx_append, List.reverse_append]; simp
      have hStep : b0.sliceBuffer (init ++ [last]) =
          (match last with | some v => b0.sliceDim init.length v | none => b0).sliceBuffer init := by
        cases last <;> simp [BufferVal.sliceBuffer, hZipRev]
      rw [hStep]
      cases last with
      | none =>
        rw [ih init b0 hInitLen (by simp at hle; omega)]; simp
      | some v =>
        have hRank1 : (b0.sliceDim init.length v).rank = b0.rank - 1 := by
          unfold BufferVal.sliceDim BufferVal.rank
          simp [hLastLt, List.length_eraseIdx_of_lt hLastLt]
        rw [ih init _ hInitLen (by rw [hRank1]; simp at hle; omega), hRank1]
        simp; omega
  have hInsInj : ∀ (vs : List (Option Int)) (c₁ c₂ : Coord) (r : Nat),
      vs.length ≤ r →
      (∀ d < r, (insertSlicedCoords vs c₁).getD d 0 = (insertSlicedCoords vs c₂).getD d 0) →
      ∀ k < r - (vs.filter Option.isSome).length, c₁.getD k 0 = c₂.getD k 0 := by
    intro vs
    induction vs with
    | nil => intro c₁ c₂ r _ hEq k hk; exact hEq k (by simpa using hk)
    | cons a rest ih =>
      intro c₁ c₂ r hle hEq k hk
      cases a with
      | some v =>
        simp only [insertSlicedCoords] at hEq
        simp only [List.filter_cons, Option.isSome_some, ↓reduceIte, List.length_cons] at hk
        apply ih c₁ c₂ (r - 1) (by simp at hle; omega) _ k (by omega)
        intro d hd
        exact hEq (d + 1) (by omega)
      | none =>
        simp only [insertSlicedCoords_cons_none] at hEq
        simp only [List.filter_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at hk
        cases k with
        | zero => exact hEq 0 (by simp at hle; omega)
        | succ k' =>
          have hTail : ∀ c : Coord, c.tail.getD k' 0 = c.getD (k' + 1) 0 := by
            intro c; cases c <;> rfl
          rw [← hTail c₁, ← hTail c₂]
          apply ih c₁.tail c₂.tail (r - 1) (by simp at hle; omega) _ k' (by omega)
          intro d hd
          exact hEq (d + 1) (by omega)
  intro c₁ c₂ h1 h2 hfold d hd
  rw [hMap c₁, hMap c₂] at hfold
  have hC1 : b.ContainsCoord (insertSlicedCoords vals c₁) := (hCont c₁).mp ⟨h1, hSliceOk⟩
  have hC2 : b.ContainsCoord (insertSlicedCoords vals c₂) := (hCont c₂).mp ⟨h2, hSliceOk⟩
  have hEqIns := hInj _ _ hC1 hC2 hfold
  rw [hRankS] at hd
  exact hInsInj vals c₁ c₂ b.rank hLen hEqIns d hd

/-- `dropSlicedCoords` cancels `insertSlicedCoords` on every unsliced coordinate index! -/
theorem dropSlicedCoords_insertSlicedCoords :
    ∀ (slices : List (Option Expr)) (vals : List (Option Int)) (c : Coord),
      slices.length = vals.length →
      (∀ d : Nat, (slices[d]?.bind id).isSome = (vals[d]?.bind id).isSome) →
      ∀ (k : Nat),
        (dropSlicedCoords slices (insertSlicedCoords vals c)).getD k 0 = c.getD k 0 := by
  suffices ∀ (slices : List (Option Expr)) (vals : List (Option Int)) (c : Coord),
      slices.length = vals.length →
      (∀ d : Nat, (slices[d]?.bind id).isSome = (vals[d]?.bind id).isSome) →
      ∀ k : Nat, (dropSlicedCoords slices (insertSlicedCoords vals c)).getD k 0 = c.getD k 0 from this
  -- Prove a slight generalization with `offset` on `slices`? Even simpler: unfold `dropSlicedCoords` directly on `cons`!
  have hDropCons : ∀ (s? : Option Expr) (srest : List (Option Expr)) (x : Int) (xs : Coord),
      dropSlicedCoords (s? :: srest) (x :: xs) =
        match s? with
        | some _ => dropSlicedCoords srest xs
        | none => x :: dropSlicedCoords srest xs := by
    intro s? srest x xs
    unfold dropSlicedCoords
    simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero]
    have hShift : ∀ (k : Nat) (ys : Coord),
        ((ys.zipIdx (k + 1)).filterMap fun p =>
          match (s? :: srest)[p.2]? with | some (some _) => none | _ => some p.1) =
        ((ys.zipIdx k).filterMap fun p =>
          match srest[p.2]? with | some (some _) => none | _ => some p.1) := by
      intro k ys
      induction ys generalizing k with
      | nil => rfl
      | cons y yr ih =>
        simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]
        rw [ih (k + 1)]
    cases s? with
    | none => exact congrArg (x :: ·) (hShift 0 xs)
    | some _ => exact hShift 0 xs
  have hDropNil : ∀ (xs : Coord), dropSlicedCoords [] xs = xs := by
    intro xs
    unfold dropSlicedCoords
    suffices ∀ k : Nat, (xs.zipIdx k).filterMap (fun p => match ([] : List (Option Expr))[p.2]? with | some (some _) => none | _ => some p.1) = xs from this 0
    intro k; induction xs generalizing k with
    | nil => rfl
    | cons x xr ih =>
      simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_nil]
      exact congrArg (x :: ·) (ih (k + 1))
  intro slices
  induction slices with
  | nil =>
    intro vals c hlen _ k
    cases vals with
    | cons _ _ => simp at hlen
    | nil => simp [insertSlicedCoords, hDropNil]
  | cons s? srest ih =>
    intro vals c hlen hshape k
    cases vals with
    | nil => simp at hlen
    | cons v? vrest =>
      have h0 := hshape 0
      simp only [List.getElem?_cons_zero, Option.bind_some, id_eq] at h0
      have hRestShape : ∀ d, (srest[d]?.bind id).isSome = (vrest[d]?.bind id).isSome :=
        fun d => by simpa using hshape (d + 1)
      cases s? with
      | some e =>
        cases v? with
        | none => simp at h0
        | some v =>
          simp only [insertSlicedCoords, hDropCons]
          exact ih vrest c (by simpa using hlen) hRestShape k
      | none =>
        cases v? with
        | some _ => simp at h0
        | none =>
          rw [insertSlicedCoords_cons_none, hDropCons]
          cases k with
          | zero => rfl
          | succ k' =>
            have hT : c.tail.getD k' 0 = c.getD (k' + 1) 0 := by cases c <;> rfl
            rw [← hT]
            exact ih vrest c.tail (by simpa using hlen) hRestShape k'

/-- Dual direction: for any `cFull` matching `vals` on sliced dims, `insertSlicedCoords vals (dropSlicedCoords slices cFull)`
    agrees with `cFull` on EVERY index! -/
theorem insertSlicedCoords_dropSlicedCoords_getD :
    ∀ (slices : List (Option Expr)) (vals : List (Option Int)) (cFull : Coord),
      slices.length = vals.length →
      (∀ d : Nat, (slices[d]?.bind id).isSome = (vals[d]?.bind id).isSome) →
      (∀ d v, vals[d]? = some (some v) → cFull.getD d 0 = v) →
      ∀ d : Nat, (insertSlicedCoords vals (dropSlicedCoords slices cFull)).getD d 0 = cFull.getD d 0 := by
  have hDropCons : ∀ (s? : Option Expr) (srest : List (Option Expr)) (x : Int) (xs : Coord),
      dropSlicedCoords (s? :: srest) (x :: xs) =
        match s? with
        | some _ => dropSlicedCoords srest xs
        | none => x :: dropSlicedCoords srest xs := by
    intro s? srest x xs
    unfold dropSlicedCoords
    simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero]
    have hShift : ∀ (k : Nat) (ys : Coord),
        ((ys.zipIdx (k + 1)).filterMap fun p =>
          match (s? :: srest)[p.2]? with | some (some _) => none | _ => some p.1) =
        ((ys.zipIdx k).filterMap fun p =>
          match srest[p.2]? with | some (some _) => none | _ => some p.1) := by
      intro k ys
      induction ys generalizing k with
      | nil => rfl
      | cons y yr ih =>
        simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]
        rw [ih (k + 1)]
    cases s? with
    | none => exact congrArg (x :: ·) (hShift 0 xs)
    | some _ => exact hShift 0 xs
  have hDropNil : ∀ (xs : Coord), dropSlicedCoords [] xs = xs := by
    intro xs
    unfold dropSlicedCoords
    suffices ∀ k : Nat, (xs.zipIdx k).filterMap (fun p => match ([] : List (Option Expr))[p.2]? with | some (some _) => none | _ => some p.1) = xs from this 0
    intro k; induction xs generalizing k with
    | nil => rfl
    | cons x xr ih =>
      simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_nil]
      exact congrArg (x :: ·) (ih (k + 1))
  intro slices
  induction slices with
  | nil =>
    intro vals cFull hlen _ _ d
    cases vals with
    | cons _ _ => simp at hlen
    | nil => simp [insertSlicedCoords, hDropNil]
  | cons s? srest ih =>
    intro vals cFull hlen hshape hmatch d
    cases vals with
    | nil => simp at hlen
    | cons v? vrest =>
      have h0 := hshape 0
      simp only [List.getElem?_cons_zero, Option.bind_some, id_eq] at h0
      have hRestShape : ∀ i, (srest[i]?.bind id).isSome = (vrest[i]?.bind id).isSome :=
        fun i => by simpa using hshape (i + 1)
      cases s? with
      | some e =>
        cases v? with
        | none => simp at h0
        | some v =>
          cases cFull with
          | nil =>
            have hv0 : (0 : Int) = v := hmatch 0 v rfl
            cases d with
            | zero => simp [insertSlicedCoords, ← hv0]
            | succ d' =>
              simp only [insertSlicedCoords, dropSlicedCoords, List.zipIdx_nil, List.filterMap_nil]
              have hRestM : ∀ i w, vrest[i]? = some (some w) → ([] : Coord).getD i 0 = w :=
                fun i w hi => hmatch (i + 1) w (by simpa using hi)
              simpa [dropSlicedCoords] using ih vrest [] (by simpa using hlen) hRestShape hRestM d'
          | cons x xs =>
            have hv0 : x = v := hmatch 0 v rfl
            rw [hDropCons]
            cases d with
            | zero => simp [insertSlicedCoords, hv0]
            | succ d' =>
              have hRestM : ∀ i w, vrest[i]? = some (some w) → xs.getD i 0 = w :=
                fun i w hi => hmatch (i + 1) w (by simpa using hi)
              simpa [insertSlicedCoords] using ih vrest xs (by simpa using hlen) hRestShape hRestM d'
      | none =>
        cases v? with
        | some _ => simp at h0
        | none =>
          cases cFull with
          | nil =>
            simp only [dropSlicedCoords, List.zipIdx_nil, List.filterMap_nil, insertSlicedCoords]
            cases d with
            | zero => rfl
            | succ d' =>
              have hRestM : ∀ i w, vrest[i]? = some (some w) → ([] : Coord).getD i 0 = w :=
                fun i w hi => hmatch (i + 1) w (by simpa using hi)
              simpa [dropSlicedCoords] using ih vrest [] (by simpa using hlen) hRestShape hRestM d'
          | cons x xs =>
            rw [hDropCons, insertSlicedCoords_cons_none]
            cases d with
            | zero => rfl
            | succ d' =>
              have hRestM : ∀ i w, vrest[i]? = some (some w) → xs.getD i 0 = w :=
                fun i w hi => hmatch (i + 1) w (by simpa using hi)
              simpa using ih vrest xs (by simpa using hlen) hRestShape hRestM d'

/-! ### `Heap.writeBuf` & `execCopyStmt` Exact Lemmas -/

theorem writeBuf_ok_props {h h' : Heap} {b : BufferVal} {id : AllocId} {a : Alloc}
    {c : Coord} {v : Val}
    (hBack : b.backing = .alloc id) (hGet : h.get? id = some a) (hAlive : a.alive = true)
    (hCont : b.ContainsCoord c)
    (hW : h.writeBuf b c v = some h') :
    Heap.SameOutside [id] h h' ∧
    h'.get? id = some (a.write (b.toAllocCoord c) v) ∧
    h'.readBuf b c = some v ∧
    (∀ key : Coord, key ≠ foldCoord a.dims (b.toAllocCoord c) →
      (a.write (b.toAllocCoord c) v).cells key = a.cells key) := by
  unfold Heap.writeBuf at hW
  rw [(containsCoord_iff b c).mpr hCont, hBack] at hW
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGet, hAlive, Option.some.injEq] at hW
  subst hW
  have hidLt : id.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hGet).1
  have hGetId : (Heap.mk (h.allocs.set id.id (a.write (b.toAllocCoord c) v))).get? id =
      some (a.write (b.toAllocCoord c) v) := by
    simp [Heap.get?, List.getElem?_set_self hidLt]
  refine ⟨?_, hGetId, ?_, ?_⟩
  · intro id' a' hne hget'
    have hneId : id.id ≠ id'.id := fun heq => hne (by
      simp only [List.mem_singleton]; cases id; cases id'; simp_all)
    simpa [Heap.get?, List.getElem?_set_ne hneId] using hget'
  · unfold Heap.readBuf
    rw [(containsCoord_iff b c).mpr hCont, hBack]
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    rw [hGetId]
    simp [hAlive, Alloc.read, Alloc.write]
  · intro key hne
    simp [Alloc.write, hne]

theorem writeBuf_exists {h : Heap} {b : BufferVal} {id : AllocId} {a : Alloc}
    {c : Coord} {v : Val}
    (hBack : b.backing = .alloc id) (hGet : h.get? id = some a) (hAlive : a.alive = true)
    (hCont : b.ContainsCoord c) :
    ∃ h', h.writeBuf b c v = some h' := by
  unfold Heap.writeBuf
  rw [(containsCoord_iff b c).mpr hCont, hBack]
  simp [hGet, hAlive]

theorem bindOutputCoords_congr (env : Env) (dims : List Var) {c₁ c₂ : Coord}
    (h : ∀ i < dims.length, c₁.getD i 0 = c₂.getD i 0) :
    bindOutputCoords env dims c₁ = bindOutputCoords env dims c₂ := by
  unfold bindOutputCoords
  suffices ∀ (offset : Nat) (ds : List Var) (e : Env),
      (∀ i < ds.length, c₁.getD (offset + i) 0 = c₂.getD (offset + i) 0) →
      (ds.zipIdx offset).foldl (fun e' (v, i) => e'.set v (.int (c₁.getD i 0))) e =
      (ds.zipIdx offset).foldl (fun e' (v, i) => e'.set v (.int (c₂.getD i 0))) e from
    this 0 dims env (by simpa using h)
  intro offset ds
  induction ds generalizing offset with
  | nil => intro _ _; rfl
  | cons v rest ih =>
    intro e he
    simp only [List.zipIdx_cons, List.foldl_cons]
    have h0 : c₁.getD offset 0 = c₂.getD offset 0 := by simpa using he 0 (by simp)
    rw [h0]
    exact ih (offset + 1) _ (fun i hi => by
      have hEq : offset + 1 + i = offset + (i + 1) := by omega
      rw [hEq]; exact he (i + 1) (by simp; omega))

theorem evalIntExprList_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {es : List Expr} {ns : List Int}
    (hPure : isPureExprList es = true) :
    evalIntExprList fnEnv td env st es = .ok (ns, st') ↔
      es.mapM (evalPureInt fnEnv env) = .ok ns ∧ st' = st := by
  induction es generalizing ns st' with
  | nil =>
    simp only [evalIntExprList, List.mapM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
  | cons e rest ih =>
    simp only [isPureExprList, Bool.and_eq_true] at hPure
    simp only [evalIntExprList, List.mapM_cons, bind, Except.bind, pure, Except.pure]
    rw [evalExpr_eq_evalPureExpr hPure.1]
    cases he : evalPureExpr fnEnv env e with
    | error err =>
      have hp : evalPureInt fnEnv env e = .error err := by unfold evalPureInt; simp [he, bind, Except.bind]
      simp [hp, Except.map]
    | ok v =>
      cases v with
      | buf _ | ptr _ | task _ =>
        have hp : evalPureInt fnEnv env e = .error (.typeMismatch "expected pure integer") := by
          unfold evalPureInt; simp [he, bind, Except.bind]
        simp [hp, Except.map]
      | int n =>
        have hp : evalPureInt fnEnv env e = .ok n := by
          unfold evalPureInt; simp [he, bind, Except.bind]
        simp only [hp, Except.map]
        cases hRest : evalIntExprList fnEnv td env st rest with
        | error _ =>
          constructor
          · intro h; simp at h
          · rintro ⟨h1, rfl⟩
            cases hM : rest.mapM (evalPureInt fnEnv env) with
            | error _ => simp [hM] at h1
            | ok ms =>
              have hOk := (ih hPure.2 (ns := ms) (st' := st')).mpr ⟨hM, rfl⟩
              rw [hRest] at hOk; simp at hOk
        | ok p =>
          rcases p with ⟨ms, st1⟩
          obtain ⟨hM, hst1⟩ := (ih hPure.2 (ns := ms) (st' := st1)).mp hRest
          subst hst1
          simp only [hM, Except.ok.injEq]
          constructor
          · rintro h; cases h; exact ⟨rfl, rfl⟩
          · rintro ⟨rfl, rfl⟩; rfl

/-! ### `Box.allCoords` Uniqueness & `execCopyStmt` Exact Lemmas -/

theorem nodup_map_of_inj {α β : Type} {f : α → β} (hinj : ∀ a b, f a = f b → a = b) :
    ∀ {l : List α}, l.Nodup → (l.map f).Nodup
  | [], _ => List.nodup_nil
  | a :: rest, hnd => by
    obtain ⟨haNot, hndR⟩ := List.nodup_cons.mp hnd
    refine List.nodup_cons.mpr ⟨fun hmem => ?_, nodup_map_of_inj hinj hndR⟩
    obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hmem
    exact haNot ((hinj b a hEq) ▸ hb)

theorem interval_elements_nodup (iv : Interval) : iv.elements.Nodup := by
  unfold Interval.elements
  split
  · exact nodup_map_of_inj (fun a b hab => by omega) List.nodup_range
  · exact List.nodup_nil

theorem box_allCoords_nodup : ∀ (box : Box), (Box.allCoords box).Nodup
  | [] => by simp [Box.allCoords]
  | iv :: rest => by
    simp only [Box.allCoords]
    have hEl := interval_elements_nodup iv
    have hRest := box_allCoords_nodup rest
    suffices ∀ (xs : List Int), xs.Nodup →
        (xs.flatMap fun x => (Box.allCoords rest).map fun ys => x :: ys).Nodup from
      this iv.elements hEl
    intro xs
    induction xs with
    | nil => intro _; exact List.nodup_nil
    | cons x xrest ih =>
      intro hnd
      obtain ⟨hxNot, hndR⟩ := List.nodup_cons.mp hnd
      simp only [List.flatMap_cons, List.nodup_append]
      refine ⟨nodup_map_of_inj (fun _ _ h => (List.cons.inj h).2) hRest, ih hndR, ?_⟩
      intro c₁ hc₁ c₂ hc₂ heq
      subst heq
      obtain ⟨ys₁, _, rfl⟩ := List.mem_map.mp hc₁
      obtain ⟨x₂, hx₂, hc₂'⟩ := List.mem_flatMap.mp hc₂
      obtain ⟨ys₂, _, hEq2⟩ := List.mem_map.mp hc₂'
      have hxEq : x₂ = x := (List.cons.inj hEq2).1
      exact hxNot (hxEq ▸ hx₂)

theorem writeBuf_allocs_length {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hW : h.writeBuf b c v = some h') : h'.allocs.length = h.allocs.length := by
  unfold Heap.writeBuf at hW
  split at hW; · simp at hW
  · cases hbk : b.backing with
    | none => simp [hbk] at hW
    | const _ => simp [hbk] at hW
    | alloc id =>
      rw [hbk] at hW
      cases hg : h.get? id with
      | none => simp [hg] at hW
      | some a =>
        simp only [hg] at hW
        split at hW
        · simp only [Option.some.injEq] at hW; subst hW; simp
        · simp at hW

theorem readBuf_eq_of_sameOutside_len {h₀ h₁ : Heap} {dstId : AllocId} {b : BufferVal}
    (hFrame : Heap.SameOutside [dstId] h₀ h₁)
    (hLen : h₁.allocs.length = h₀.allocs.length)
    (hne : b.backing ≠ .alloc dstId) (c : Coord) :
    h₁.readBuf b c = h₀.readBuf b c := by
  unfold Heap.readBuf
  split
  · rfl
  · cases hb : b.backing with
    | none => rfl
    | const _ => rfl
    | alloc id =>
      have hne' : id ≠ dstId := fun h => hne (h ▸ hb)
      cases hg : h₀.get? id with
      | none =>
        have hge : h₀.allocs.length ≤ id.id := List.getElem?_eq_none_iff.mp hg
        have hg1 : h₁.get? id = none := List.getElem?_eq_none (by omega)
        simp [hg, hg1]
      | some a =>
        have hg1 := hFrame id a (by simp [hne']) hg
        simp [hg, hg1]

/-- Postcondition for a single destination coordinate `c` in `execCopyStmt_sound`. -/
def CopyCellPost (st st' : RuntimeState) (srcBuf dstBuf : BufferVal)
    (padBuf? : Option BufferVal) (c cCanon cSrc : Coord) : Prop :=
  if !srcBuf.isNull && srcBuf.containsCoord cSrc then
    ∃ v, st.heap.readBuf srcBuf cSrc = some v ∧ st'.heap.readBuf dstBuf c = some v
  else
    match padBuf? with
    | some padBuf =>
      (!padBuf.isNull && padBuf.containsCoord cCanon) = true ∧
      ∃ v, st.heap.readBuf padBuf cCanon = some v ∧ st'.heap.readBuf dstBuf c = some v
    | none =>
      st'.heap.readBuf dstBuf c = st.heap.readBuf dstBuf c

/-- **Aliased-safe Soundness of `execCopyStmt`**: generalizes `execCopyStmt_sound` to allow
    `srcBuf.backing = .alloc dstId` when every interior destination coordinate maps to the exact
    same folded storage slot in `a₀` (`foldCoord a₀.dims (srcBuf.toAllocCoord cSrc) = foldCoord a₀.dims (dstBuf.toAllocCoord c)`). -/
theorem execCopyStmt_aliased_sound {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hExec : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st'.sems = st.sems ∧ st'.trace = st.trace ∧ st'.nextTraceToken = st.nextTraceToken ∧
    st'.heap.allocs.length = st.heap.allocs.length ∧
    Heap.SameOutside (dstBuf.allocId?.toList) st.heap st'.heap ∧
    (∀ (dstId : AllocId) (a₀ : Alloc),
      dstBuf.backing = .alloc dstId →
      st.heap.get? dstId = some a₀ →
      a₀.alive = true →
      NonBroadcast dstBuf →
      CoordMapInRange dstBuf →
      InjectiveStorage dstBuf a₀.dims →
      (srcBuf.backing ≠ .alloc dstId ∨
        (srcBuf.backing = .alloc dstId ∧
          ∀ c cSrc, dstBuf.ContainsCoord c →
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX (canonCoord dstBuf.rank c))) = .ok cSrc →
            srcBuf.ContainsCoord cSrc →
            foldCoord a₀.dims (srcBuf.toAllocCoord cSrc) = foldCoord a₀.dims (dstBuf.toAllocCoord c))) →
      (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) →
      ∃ a₁ : Alloc,
        st'.heap.get? dstId = some a₁ ∧
        a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧
        a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
        (∀ key : Coord, ¬ CellInWrittenRegion [dstBuf] dstId a₀.dims key →
          a₁.cells key = a₀.cells key) ∧
        ∀ c : Coord, dstBuf.ContainsCoord c →
          let cCanon := canonCoord dstBuf.rank c
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX cCanon)) = .ok cSrc ∧
            CopyCellPost st st' srcBuf dstBuf padBuf? c cCanon cSrc) := by
  unfold execCopyStmt at hExec
  by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
  · simp only [hSkip, ↓reduceIte, pure, Except.pure, Except.ok.injEq] at hExec; subst hExec
    refine ⟨rfl, rfl, rfl, rfl, Heap.sameOutside_refl _ _, fun dstId a₀ hBack hGet hAlive hNb _ _ _ _ => ?_⟩
    have hEmp : dstBuf.isEmpty = true := by
      simp only [Bool.or_eq_true, BufferVal.isNull, BufBacking.isNone, hBack] at hSkip
      rcases hSkip with h1 | h2
      · exact h1
      · simp at h2
    refine ⟨a₀, hGet, rfl, rfl, rfl, rfl, fun _ _ => rfl, fun c hc =>
      absurd hc ((isEmpty_iff_no_coord hNb).mp hEmp c)⟩
  · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hExec
    let stepFn : RuntimeState → Coord → Except EvalError RuntimeState := fun curSt c => do
      let envC := bindOutputCoords env dstX c
      let (cSrc, st₁) ← evalIntExprList fnEnv td envC curSt srcX
      if !srcBuf.isNull && srcBuf.containsCoord cSrc then
        match st₁.heap.readBuf srcBuf cSrc with
        | some v =>
          match st₁.heap.writeBuf dstBuf c v with
          | some h' => .ok { st₁ with heap := h' }
          | none => .error .outOfBounds
        | none => .error .outOfBounds
      else
        match padBuf? with
        | some padBuf =>
          if !padBuf.isNull && padBuf.containsCoord c then
            match st₁.heap.readBuf padBuf c with
            | some v =>
              match st₁.heap.writeBuf dstBuf c v with
              | some h' => .ok { st₁ with heap := h' }
              | none => .error .outOfBounds
            | none => .error .outOfBounds
          else .error .outOfBounds
        | none => .ok st₁
    have hPres : ∀ (coords : List Coord) (s0 s1 : RuntimeState),
        coords.foldlM stepFn s0 = .ok s1 →
        s1.sems = s0.sems ∧ s1.trace = s0.trace ∧ s1.nextTraceToken = s0.nextTraceToken ∧
        s1.heap.allocs.length = s0.heap.allocs.length ∧
        Heap.SameOutside (dstBuf.allocId?.toList) s0.heap s1.heap := by
      intro coords
      induction coords with
      | nil =>
        intro s0 s1 h0; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h0; subst h0
        exact ⟨rfl, rfl, rfl, rfl, Heap.sameOutside_refl _ _⟩
      | cons c rest ih =>
        intro s0 s1 h0
        rw [List.foldlM_cons] at h0
        simp only [bind, Except.bind] at h0
        cases hStep : stepFn s0 c with
        | error _ => simp [hStep] at h0
        | ok sNext =>
          simp only [hStep] at h0
          obtain ⟨h1, h2, h3, h4, h5⟩ := ih sNext s1 h0
          dsimp only [stepFn] at hStep
          simp only [bind, Except.bind] at hStep
          cases hEv : evalIntExprList fnEnv td (bindOutputCoords env dstX c) s0 srcX with
          | error _ => simp [hEv] at hStep
          | ok pEv =>
            rcases pEv with ⟨cSrc, st1⟩
            obtain ⟨_, hst1⟩ := (evalIntExprList_of_pure_ok_iff hPureX).mp hEv
            subst st1
            simp only [hEv] at hStep
            have hStepW : ∀ {v : Val} {h' : Heap}, s0.heap.writeBuf dstBuf c v = some h' →
                h'.allocs.length = s0.heap.allocs.length ∧
                Heap.SameOutside (dstBuf.allocId?.toList) s0.heap h' := by
              intro v h' hw
              refine ⟨writeBuf_allocs_length hw, ?_⟩
              unfold Heap.writeBuf at hw
              split at hw; · simp at hw
              · cases hbk : dstBuf.backing with
                | none => simp [hbk] at hw
                | const _ => simp [hbk] at hw
                | alloc id =>
                  rw [hbk] at hw
                  cases hg : s0.heap.get? id with
                  | none => simp [hg] at hw
                  | some a =>
                    simp only [hg] at hw
                    split at hw
                    · simp only [Option.some.injEq] at hw; subst hw
                      intro id' a' hnot hget'
                      have hneId : id.id ≠ id'.id := fun heq => hnot (by
                        simp [BufferVal.allocId?, BufBacking.allocId?, hbk]; cases id; cases id'; simp_all)
                      simpa [Heap.get?, List.getElem?_set_ne hneId] using hget'
                    · simp at hw
            by_cases hInS : (!srcBuf.isNull && srcBuf.containsCoord cSrc) = true
            · simp only [hInS, ↓reduceIte] at hStep
              cases hr : s0.heap.readBuf srcBuf cSrc with
              | none => simp [hr] at hStep
              | some v =>
                simp only [hr] at hStep
                cases hw : s0.heap.writeBuf dstBuf c v with
                | none => simp [hw] at hStep
                | some h' =>
                  simp only [hw, Except.ok.injEq] at hStep; subst sNext
                  obtain ⟨hlw, hsw⟩ := hStepW hw
                  exact ⟨h1, h2, h3, h4.trans hlw, Heap.sameOutside_trans hsw h5⟩
            · simp only [hInS, Bool.false_eq_true, ↓reduceIte] at hStep
              rcases (show padBuf? = none ∨ ∃ pb, padBuf? = some pb by cases padBuf? <;> simp) with hpad | ⟨padBuf, hpad⟩
              · simp only [hpad, Except.ok.injEq] at hStep; subst sNext
                exact ⟨h1, h2, h3, h4, h5⟩
              · simp only [hpad] at hStep
                by_cases hInP : (!padBuf.isNull && padBuf.containsCoord c) = true
                · simp only [hInP, ↓reduceIte] at hStep
                  cases hr : s0.heap.readBuf padBuf c with
                  | none => simp [hr] at hStep
                  | some v =>
                    simp only [hr] at hStep
                    cases hw : s0.heap.writeBuf dstBuf c v with
                    | none => simp [hw] at hStep
                    | some h' =>
                      simp only [hw, Except.ok.injEq] at hStep; subst sNext
                      obtain ⟨hlw, hsw⟩ := hStepW hw
                      exact ⟨h1, h2, h3, h4.trans hlw, Heap.sameOutside_trans hsw h5⟩
                · simp [hInP] at hStep
    obtain ⟨hSems, hTrace, hTok, hLen0, hSO⟩ := hPres _ st st' hExec
    refine ⟨hSems, hTrace, hTok, hLen0, hSO, fun dstId a₀ hBack hGet0 hAlive0 hNb hCM hInj hSrcOk hDisjP => ?_⟩
    have hNotEmp : dstBuf.isEmpty = false := by
      cases he : dstBuf.isEmpty <;> simp [he] at hSkip ⊢
    -- Inductive invariant over `done` prefix of `Box.allCoords dstBuf.domain`.
    let P (done : List Coord) (curSt : RuntimeState) : Prop :=
      curSt.heap.allocs.length = st.heap.allocs.length ∧
      Heap.SameOutside [dstId] st.heap curSt.heap ∧
      (∀ c' ∈ done, c' ∈ Box.allCoords dstBuf.domain) ∧
      ∃ a : Alloc,
        curSt.heap.get? dstId = some a ∧
        a.dims = a₀.dims ∧ a.elemSize = a₀.elemSize ∧ a.storage = a₀.storage ∧ a.alive = true ∧
        (∀ key : Coord, (∀ c' ∈ done, foldCoord a₀.dims (dstBuf.toAllocCoord c') ≠ key) →
          a.cells key = a₀.cells key) ∧
        ∀ c' ∈ done,
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c')) = .ok cSrc ∧
            CopyCellPost st curSt srcBuf dstBuf padBuf? c' c' cSrc
    -- Helper: distinct coordinates in `Box.allCoords dstBuf.domain` have distinct folded keys.
    have hDistinctKey : ∀ {c₁ c₂ : Coord},
        c₁ ∈ Box.allCoords dstBuf.domain → c₂ ∈ Box.allCoords dstBuf.domain → c₁ ≠ c₂ →
        foldCoord a₀.dims (dstBuf.toAllocCoord c₁) ≠ foldCoord a₀.dims (dstBuf.toAllocCoord c₂) := by
      intro c₁ c₂ h1 h2 hne hfold
      obtain ⟨hl1, hd1⟩ := (Box.mem_allCoords_iff _ _).mp h1
      obtain ⟨hl2, hd2⟩ := (Box.mem_allCoords_iff _ _).mp h2
      have hRankDom : dstBuf.domain.length = dstBuf.rank := by simp [BufferVal.domain, BufferVal.rank]
      have hC1 : dstBuf.ContainsCoord c₁ := (containsCoord_iff_domain hNb c₁).mpr hd1
      have hC2 : dstBuf.ContainsCoord c₂ := (containsCoord_iff_domain hNb c₂).mpr hd2
      have hEqD := hInj c₁ c₂ hC1 hC2 hfold
      apply hne
      apply List.ext_getElem (by omega)
      intro i hi1 hi2
      have hEqI := hEqD i (by omega)
      simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using hEqI
    -- Induction on remaining coordinates `rem`.
    have hFoldInv : ∀ (rem done : List Coord) (s0 s1 : RuntimeState),
        rem.Nodup →
        (∀ c ∈ rem, c ∈ Box.allCoords dstBuf.domain) →
        (∀ c ∈ rem, c ∉ done) →
        P done s0 →
        rem.foldlM stepFn s0 = .ok s1 →
        P (done ++ rem) s1 := by
      intro rem
      induction rem with
      | nil =>
        intro done s0 s1 _ _ _ hP h0
        simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h0; subst h0
        simpa using hP
      | cons c rest ih =>
        intro done s0 s1 hNd hSub hDisj hP h0
        obtain ⟨hcNotRest, hNdRest⟩ := List.nodup_cons.mp hNd
        have hcInAll : c ∈ Box.allCoords dstBuf.domain := hSub c List.mem_cons_self
        have hcNotDone : c ∉ done := hDisj c List.mem_cons_self
        have hcCont : dstBuf.ContainsCoord c :=
          (containsCoord_iff_domain hNb c).mpr ((Box.mem_allCoords_iff _ _).mp hcInAll).2
        obtain ⟨hLenS0, hFrameS0, hDoneInAll, a, hGetA, hDimsA, hEsA, hStA, hAlA, hUntouched, hDoneOk⟩ := hP
        rw [List.foldlM_cons] at h0
        simp only [bind, Except.bind] at h0
        cases hStep : stepFn s0 c with
        | error _ => simp [hStep] at h0
        | ok sNext =>
          simp only [hStep] at h0
          dsimp only [stepFn] at hStep
          simp only [bind, Except.bind] at hStep
          cases hEvR : evalIntExprList fnEnv td (bindOutputCoords env dstX c) s0 srcX with
          | error _ => simp [hEvR] at hStep
          | ok pEv =>
            rcases pEv with ⟨cSrc, st1⟩
            obtain ⟨hEv, hst1⟩ := (evalIntExprList_of_pure_ok_iff hPureX).mp hEvR
            subst st1
            simp only [hEvR] at hStep
            have hLiftWrite : ∀ {v : Val} {h' : Heap},
                s0.heap.writeBuf dstBuf c v = some h' →
                CopyCellPost st { s0 with heap := h' } srcBuf dstBuf padBuf? c c cSrc →
                P (done ++ [c]) { s0 with heap := h' } := by
              intro v h' hw hPostC
              obtain ⟨hSOw, hGetA', _, hCellsNe⟩ := writeBuf_ok_props hBack hGetA hAlA hcCont hw
              have hLenH' : h'.allocs.length = st.heap.allocs.length :=
                (writeBuf_allocs_length hw).trans hLenS0
              have hFrameH' : Heap.SameOutside [dstId] st.heap h' :=
                Heap.sameOutside_trans hFrameS0 hSOw
              refine ⟨hLenH', hFrameH', ?_, a.write (dstBuf.toAllocCoord c) v, hGetA',
                by simpa [Alloc.write] using hDimsA, by simpa [Alloc.write] using hEsA,
                by simpa [Alloc.write] using hStA, by simpa [Alloc.write] using hAlA, ?_, ?_⟩
              · intro c' hc'
                rcases List.mem_append.mp hc' with hd | hs
                · exact hDoneInAll c' hd
                · simp only [List.mem_singleton] at hs; subst c'; exact hcInAll
              · intro key hKey
                have hneC : key ≠ foldCoord a.dims (dstBuf.toAllocCoord c) := by
                  rw [hDimsA]
                  exact Ne.symm (hKey c (List.mem_append_right _ List.mem_cons_self))
                rw [hCellsNe key hneC]
                exact hUntouched key (fun c' hc' => hKey c' (List.mem_append_left _ hc'))
              · intro c' hc'
                rcases List.mem_append.mp hc' with hd | hs
                · obtain ⟨cSrc', hEv', hRes'⟩ := hDoneOk c' hd
                  have hneC' : c' ≠ c := fun h => hcNotDone (h ▸ hd)
                  have hKeyNe : foldCoord a.dims (dstBuf.toAllocCoord c') ≠ foldCoord a.dims (dstBuf.toAllocCoord c) := by
                    rw [hDimsA]
                    exact hDistinctKey (hDoneInAll c' hd) hcInAll hneC'
                  have hReadPres : h'.readBuf dstBuf c' = s0.heap.readBuf dstBuf c' := by
                    have hc'Cont : dstBuf.ContainsCoord c' :=
                      (containsCoord_iff_domain hNb c').mpr ((Box.mem_allCoords_iff _ _).mp (hDoneInAll c' hd)).2
                    unfold Heap.readBuf
                    rw [(containsCoord_iff _ _).mpr hc'Cont, hBack]
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                    rw [hGetA, hGetA']
                    simp [hAlA, Alloc.write, Alloc.read, hKeyNe]
                  refine ⟨cSrc', hEv', ?_⟩
                  unfold CopyCellPost at hRes' ⊢
                  rw [hReadPres]; exact hRes'
                · simp only [List.mem_singleton] at hs; subst c'
                  exact ⟨cSrc, hEv, hPostC⟩
            have hStepP : P (done ++ [c]) sNext := by
              by_cases hInS : (!srcBuf.isNull && srcBuf.containsCoord cSrc) = true
              · simp only [hInS, ↓reduceIte] at hStep
                cases hr : s0.heap.readBuf srcBuf cSrc with
                | none => simp [hr] at hStep
                | some v =>
                  simp only [hr] at hStep
                  cases hw : s0.heap.writeBuf dstBuf c v with
                  | none => simp [hw] at hStep
                  | some h' =>
                    simp only [hw, Except.ok.injEq] at hStep; subst sNext
                    have hRd0 : st.heap.readBuf srcBuf cSrc = some v := by
                      rcases hSrcOk with hDisjS | ⟨hSrcBk, hFoldEq⟩
                      · rw [← readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 hDisjS cSrc]; exact hr
                      · have hSrcContB : srcBuf.containsCoord cSrc = true := (Bool.and_eq_true _ _ |>.mp hInS).2
                        have hSrcCont : srcBuf.ContainsCoord cSrc := (containsCoord_iff _ _).mp hSrcContB
                        have hLenC : c.length = dstBuf.rank := by
                          simpa [BufferVal.domain, BufferVal.rank] using ((Box.mem_allCoords_iff _ _).mp hcInAll).1
                        have hCanonC : canonCoord dstBuf.rank c = c := canonCoord_of_length hLenC
                        have hFEq : foldCoord a₀.dims (srcBuf.toAllocCoord cSrc) =
                            foldCoord a₀.dims (dstBuf.toAllocCoord c) :=
                          hFoldEq c cSrc hcCont (by rw [hCanonC]; exact hEv) hSrcCont
                        have hCellEq : a.cells (foldCoord a₀.dims (srcBuf.toAllocCoord cSrc)) =
                            a₀.cells (foldCoord a₀.dims (srcBuf.toAllocCoord cSrc)) := by
                          rw [hFEq]
                          exact hUntouched _ (fun c' hc' =>
                            hDistinctKey (hDoneInAll c' hc') hcInAll (fun h => hcNotDone (h ▸ hc')))
                        unfold Heap.readBuf at hr ⊢
                        rw [hSrcContB, hSrcBk] at hr ⊢
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hr ⊢
                        rw [hGetA] at hr; simp only [hAlA, ↓reduceIte] at hr
                        rw [hGet0]; simp only [hAlive0, ↓reduceIte]
                        simpa [Alloc.read, hDimsA, hCellEq] using hr
                    obtain ⟨_, _, hReadC, _⟩ := writeBuf_ok_props hBack hGetA hAlA hcCont hw
                    exact hLiftWrite hw (by unfold CopyCellPost; simp [hInS, hRd0, hReadC])
              · simp only [hInS, Bool.false_eq_true, ↓reduceIte] at hStep
                rcases (show padBuf? = none ∨ ∃ pb, padBuf? = some pb by cases padBuf? <;> simp) with hpad | ⟨padBuf, hpad⟩
                · simp only [hpad, Except.ok.injEq] at hStep; subst sNext
                  refine ⟨hLenS0, hFrameS0, ?_, a, hGetA, hDimsA, hEsA, hStA, hAlA, ?_, ?_⟩
                  · intro c' hc'
                    rcases List.mem_append.mp hc' with hd | hs
                    · exact hDoneInAll c' hd
                    · simp only [List.mem_singleton] at hs; subst c'; exact hcInAll
                  · intro key hKey
                    exact hUntouched key (fun c' hc' => hKey c' (List.mem_append_left _ hc'))
                  · intro c' hc'
                    rcases List.mem_append.mp hc' with hd | hs
                    · exact hDoneOk c' hd
                    · simp only [List.mem_singleton] at hs; subst c'
                      refine ⟨cSrc, hEv, ?_⟩
                      unfold CopyCellPost
                      simp only [hInS, Bool.false_eq_true, ↓reduceIte, hpad]
                      have hCellSame : a.cells (foldCoord a₀.dims (dstBuf.toAllocCoord c)) =
                          a₀.cells (foldCoord a₀.dims (dstBuf.toAllocCoord c)) :=
                        hUntouched _ (fun c' hc' => hDistinctKey (hDoneInAll c' hc') hcInAll (fun h => hcNotDone (h ▸ hc')))
                      unfold Heap.readBuf
                      rw [(containsCoord_iff _ _).mpr hcCont, hBack]
                      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
                      rw [hGetA, hGet0]
                      simp only [hAlA, hAlive0, Alloc.read, hDimsA, hCellSame]
                · simp only [hpad] at hStep
                  by_cases hInP : (!padBuf.isNull && padBuf.containsCoord c) = true
                  · simp only [hInP, ↓reduceIte] at hStep
                    cases hr : s0.heap.readBuf padBuf c with
                    | none => simp [hr] at hStep
                    | some v =>
                      simp only [hr] at hStep
                      cases hw : s0.heap.writeBuf dstBuf c v with
                      | none => simp [hw] at hStep
                      | some h' =>
                        simp only [hw, Except.ok.injEq] at hStep; subst sNext
                        have hRd0 : st.heap.readBuf padBuf c = some v := by
                          rw [← readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 (hDisjP padBuf hpad) c]; exact hr
                        obtain ⟨_, _, hReadC, _⟩ := writeBuf_ok_props hBack hGetA hAlA hcCont hw
                        exact hLiftWrite hw (by unfold CopyCellPost; simp [hInS, hpad, hInP, hRd0, hReadC])
                  · simp [hInP] at hStep
            have hEq : done ++ c :: rest = (done ++ [c]) ++ rest := by simp
            rw [hEq]
            exact ih (done ++ [c]) sNext s1 hNdRest
              (fun x hx => hSub x (List.mem_cons_of_mem _ hx))
              (fun x hx hmem => by
                rcases List.mem_append.mp hmem with h1 | h2
                · exact hDisj x (List.mem_cons_of_mem _ hx) h1
                · simp only [List.mem_singleton] at h2; subst h2; exact hcNotRest hx)
              hStepP h0
    have hP0 : P [] st :=
      ⟨rfl, Heap.sameOutside_refl _ _, by simp, a₀, hGet0, rfl, rfl, rfl, hAlive0, fun _ _ => rfl, by simp⟩
    have hPFinal := hFoldInv (Box.allCoords dstBuf.domain) [] st st'
      (box_allCoords_nodup _) (fun _ h => h) (by simp) hP0 hExec
    simp only [List.nil_append] at hPFinal
    obtain ⟨_, _, _, a₁, hGet1, hDims1, hEs1, hSt1, hAl1, hUntouched1, hAllOk⟩ := hPFinal
    refine ⟨a₁, hGet1, hDims1, hEs1, hSt1, by rw [hAl1, hAlive0], ?_, ?_⟩
    · intro key hNotWr
      apply hUntouched1 key
      intro c' hc' hfold
      apply hNotWr
      refine ⟨dstBuf, List.mem_cons_self, hBack, hNotEmp, c',
        (containsCoord_iff_domain hNb c').mpr ((Box.mem_allCoords_iff _ _).mp hc').2, hfold⟩
    · intro c hc
      let cCanon := canonCoord dstBuf.rank c
      have hAgree : ∀ d < dstBuf.rank, cCanon.getD d 0 = c.getD d 0 :=
        fun d hd => canonCoord_getD hd c
      have hcCanonCont : dstBuf.ContainsCoord cCanon := (ContainsCoord_congr dstBuf hAgree).mpr hc
      have hcCanonMem : cCanon ∈ Box.allCoords dstBuf.domain := by
        rw [Box.mem_allCoords_iff]
        exact ⟨by simp [cCanon, canonCoord_length, BufferVal.domain, BufferVal.rank],
          (containsCoord_iff_domain hNb cCanon).mp hcCanonCont⟩
      obtain ⟨cSrc, hEv, hRes⟩ := hAllOk cCanon hcCanonMem
      have hReadSt' : st'.heap.readBuf dstBuf c = st'.heap.readBuf dstBuf cCanon :=
        readBuf_congr st'.heap hCM (fun d hd => (hAgree d hd).symm)
      have hReadSt : st.heap.readBuf dstBuf c = st.heap.readBuf dstBuf cCanon :=
        readBuf_congr st.heap hCM (fun d hd => (hAgree d hd).symm)
      refine ⟨cSrc, hEv, ?_⟩
      unfold CopyCellPost at hRes ⊢
      rw [hReadSt', hReadSt]
      exact hRes

theorem execCopyStmt_sound {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hExec : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st'.sems = st.sems ∧ st'.trace = st.trace ∧ st'.nextTraceToken = st.nextTraceToken ∧
    st'.heap.allocs.length = st.heap.allocs.length ∧
    Heap.SameOutside (dstBuf.allocId?.toList) st.heap st'.heap ∧
    (∀ (dstId : AllocId) (a₀ : Alloc),
      dstBuf.backing = .alloc dstId →
      st.heap.get? dstId = some a₀ →
      a₀.alive = true →
      NonBroadcast dstBuf →
      CoordMapInRange dstBuf →
      InjectiveStorage dstBuf a₀.dims →
      srcBuf.backing ≠ .alloc dstId →
      (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) →
      ∃ a₁ : Alloc,
        st'.heap.get? dstId = some a₁ ∧
        a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧
        a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
        (∀ key : Coord, ¬ CellInWrittenRegion [dstBuf] dstId a₀.dims key →
          a₁.cells key = a₀.cells key) ∧
        ∀ c : Coord, dstBuf.ContainsCoord c →
          let cCanon := canonCoord dstBuf.rank c
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX cCanon)) = .ok cSrc ∧
            CopyCellPost st st' srcBuf dstBuf padBuf? c cCanon cSrc) := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := execCopyStmt_aliased_sound hPureX hExec
  exact ⟨h1, h2, h3, h4, h5, fun dstId a₀ hB hG hAl hNb hCM hInj hDisjS hDisjP =>
    h6 dstId a₀ hB hG hAl hNb hCM hInj (Or.inl hDisjS) hDisjP⟩

/-- Precondition for a single destination coordinate `c` in `execCopyStmt_complete`. -/
def CopyCellPre (st : RuntimeState) (srcBuf : BufferVal)
    (padBuf? : Option BufferVal) (c cSrc : Coord) : Prop :=
  if !srcBuf.isNull && srcBuf.containsCoord cSrc then
    (st.heap.readBuf srcBuf cSrc).isSome = true
  else
    match padBuf? with
    | some padBuf =>
      (!padBuf.isNull && padBuf.containsCoord c) = true ∧
      (st.heap.readBuf padBuf c).isSome = true
    | none => True

/-- **Aliased-safe Completeness of `execCopyStmt`**: allows `srcBuf.backing = .alloc dstId`
    unconditionally (since `dstId` remains live throughout the copy loop). -/
theorem execCopyStmt_aliased_complete {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hReady : (dstBuf.isEmpty || dstBuf.isNull) = true ∨
      ∃ (dstId : AllocId) (a₀ : Alloc),
        dstBuf.backing = .alloc dstId ∧
        st.heap.get? dstId = some a₀ ∧
        a₀.alive = true ∧
        NonBroadcast dstBuf ∧
        (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) ∧
        ∀ c ∈ Box.allCoords dstBuf.domain,
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c)) = .ok cSrc ∧
            CopyCellPre st srcBuf padBuf? c cSrc) :
    ∃ st', execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st' := by
  unfold execCopyStmt
  rcases hReady with hSkip | ⟨dstId, a₀, hBack, hGet0, hAl0, hNb, hDisjP, hAll⟩
  · exact ⟨st, by simp [hSkip, pure, Except.pure]⟩
  · by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
    · exact ⟨st, by simp [hSkip, pure, Except.pure]⟩
    · simp only [hSkip, Bool.false_eq_true, ↓reduceIte]
      let stepFn : RuntimeState → Coord → Except EvalError RuntimeState := fun curSt c => do
        let envC := bindOutputCoords env dstX c
        let (cSrc, st₁) ← evalIntExprList fnEnv td envC curSt srcX
        if !srcBuf.isNull && srcBuf.containsCoord cSrc then
          match st₁.heap.readBuf srcBuf cSrc with
          | some v =>
            match st₁.heap.writeBuf dstBuf c v with
            | some h' => .ok { st₁ with heap := h' }
            | none => .error .outOfBounds
          | none => .error .outOfBounds
        else
          match padBuf? with
          | some padBuf =>
            if !padBuf.isNull && padBuf.containsCoord c then
              match st₁.heap.readBuf padBuf c with
              | some v =>
                match st₁.heap.writeBuf dstBuf c v with
                | some h' => .ok { st₁ with heap := h' }
                | none => .error .outOfBounds
              | none => .error .outOfBounds
            else .error .outOfBounds
          | none => .ok st₁
      suffices ∀ (rem : List Coord) (s0 : RuntimeState),
          (∀ c ∈ rem, c ∈ Box.allCoords dstBuf.domain) →
          s0.heap.allocs.length = st.heap.allocs.length →
          Heap.SameOutside [dstId] st.heap s0.heap →
          (∃ a : Alloc, s0.heap.get? dstId = some a ∧ a.alive = true ∧ a.dims = a₀.dims ∧
            ∀ key, (a₀.cells key).isSome = true → (a.cells key).isSome = true) →
          ∃ s1, rem.foldlM stepFn s0 = .ok s1 from
        this (Box.allCoords dstBuf.domain) st (fun _ h => h) rfl (Heap.sameOutside_refl _ _)
          ⟨a₀, hGet0, hAl0, rfl, fun _ h => h⟩
      intro rem
      induction rem with
      | nil => intro s0 _ _ _ _; exact ⟨s0, rfl⟩
      | cons c rest ih =>
        intro s0 hSub hLenS0 hFrameS0 ⟨a, hGetA, hAlA, hDimsA, hMonoA⟩
        have hcInAll : c ∈ Box.allCoords dstBuf.domain := hSub c List.mem_cons_self
        have hcCont : dstBuf.ContainsCoord c :=
          (containsCoord_iff_domain hNb c).mpr ((Box.mem_allCoords_iff _ _).mp hcInAll).2
        obtain ⟨cSrc, hEv, hBranch⟩ := hAll c hcInAll
        unfold CopyCellPre at hBranch
        have hEvR := (evalIntExprList_of_pure_ok_iff (td := td) (st := s0) hPureX).mpr ⟨hEv, rfl⟩
        rw [List.foldlM_cons]
        have hStepC : ∃ sNext, stepFn s0 c = .ok sNext ∧
            sNext.heap.allocs.length = st.heap.allocs.length ∧
            Heap.SameOutside [dstId] st.heap sNext.heap ∧
            ∃ a' : Alloc, sNext.heap.get? dstId = some a' ∧ a'.alive = true ∧ a'.dims = a₀.dims ∧
              ∀ key, (a₀.cells key).isSome = true → (a'.cells key).isSome = true := by
          dsimp only [stepFn]
          simp only [bind, Except.bind, hEvR]
          by_cases hInS : (!srcBuf.isNull && srcBuf.containsCoord cSrc) = true
          · simp only [hInS, ↓reduceIte] at hBranch ⊢
            obtain ⟨v, hvCur⟩ : ∃ v, s0.heap.readBuf srcBuf cSrc = some v := by
              by_cases hSame : srcBuf.backing = .alloc dstId
              · have hSrcContB : srcBuf.containsCoord cSrc = true := (Bool.and_eq_true _ _ |>.mp hInS).2
                unfold Heap.readBuf at hBranch
                rw [hSrcContB, hSame] at hBranch
                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGet0, hAl0] at hBranch
                have hCellA : (a.cells (foldCoord a₀.dims (srcBuf.toAllocCoord cSrc))).isSome = true :=
                  hMonoA _ hBranch
                obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hCellA
                refine ⟨v, ?_⟩
                unfold Heap.readBuf
                rw [hSrcContB, hSame]
                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGetA, hAlA, Alloc.read, hDimsA, hv]
              · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hBranch
                exact ⟨v, by rw [readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 hSame cSrc]; exact hv⟩
            obtain ⟨h', hw⟩ := writeBuf_exists hBack hGetA hAlA hcCont (v := v)
            obtain ⟨hSOw, hGetA', _, _⟩ := writeBuf_ok_props hBack hGetA hAlA hcCont hw
            exact ⟨{ s0 with heap := h' }, by simp [hvCur, hw],
              (writeBuf_allocs_length hw).trans hLenS0,
              Heap.sameOutside_trans hFrameS0 hSOw,
              a.write (dstBuf.toAllocCoord c) v, hGetA', by simpa [Alloc.write] using hAlA,
              by simpa [Alloc.write] using hDimsA, fun key hk => by
                simp only [Alloc.write]; split
                · rfl
                · exact hMonoA key hk⟩
          · simp only [hInS, Bool.false_eq_true, ↓reduceIte] at hBranch ⊢
            rcases (show padBuf? = none ∨ ∃ pb, padBuf? = some pb by cases padBuf? <;> simp) with hpad | ⟨padBuf, hpad⟩
            · exact ⟨s0, by simp [hpad], hLenS0, hFrameS0, a, hGetA, hAlA, hDimsA, hMonoA⟩
            · simp only [hpad] at hBranch ⊢
              rcases hBranch with ⟨hInP, hRdP⟩
              simp only [hInP, ↓reduceIte]
              obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hRdP
              have hvCur : s0.heap.readBuf padBuf c = some v := by
                rw [readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 (hDisjP padBuf hpad) c]; exact hv
              obtain ⟨h', hw⟩ := writeBuf_exists hBack hGetA hAlA hcCont (v := v)
              obtain ⟨hSOw, hGetA', _, _⟩ := writeBuf_ok_props hBack hGetA hAlA hcCont hw
              exact ⟨{ s0 with heap := h' }, by simp [hvCur, hw],
                (writeBuf_allocs_length hw).trans hLenS0,
                Heap.sameOutside_trans hFrameS0 hSOw,
                a.write (dstBuf.toAllocCoord c) v, hGetA', by simpa [Alloc.write] using hAlA,
                by simpa [Alloc.write] using hDimsA, fun key hk => by
                  simp only [Alloc.write]; split
                  · rfl
                  · exact hMonoA key hk⟩
        obtain ⟨sNext, hStepOk, hLenN, hFrameN, hAliveN⟩ := hStepC
        simp only [bind, Except.bind, hStepOk]
        exact ih sNext (fun x hx => hSub x (List.mem_cons_of_mem _ hx)) hLenN hFrameN hAliveN

/-- **Progress / Completeness of `execCopyStmt`**:
    whenever `dstBuf` is either empty/null OR live mutable non-broadcast with disjoint `srcBuf`/`padBuf?`,
    and every coordinate in `Box.allCoords dstBuf.domain` evaluates `srcX` cleanly and has readable
    `srcBuf` (or `padBuf` when out of `srcBuf`), `execCopyStmt` succeeds! -/
theorem execCopyStmt_complete {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hReady : (dstBuf.isEmpty || dstBuf.isNull) = true ∨
      ∃ (dstId : AllocId) (a₀ : Alloc),
        dstBuf.backing = .alloc dstId ∧
        st.heap.get? dstId = some a₀ ∧
        a₀.alive = true ∧
        NonBroadcast dstBuf ∧
        srcBuf.backing ≠ .alloc dstId ∧
        (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) ∧
        ∀ c ∈ Box.allCoords dstBuf.domain,
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c)) = .ok cSrc ∧
            CopyCellPre st srcBuf padBuf? c cSrc) :
    ∃ st', execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st' :=
  execCopyStmt_aliased_complete hPureX (hReady.elim Or.inl fun ⟨dstId, a₀, h1, h2, h3, h4, _, h6, h7⟩ =>
    Or.inr ⟨dstId, a₀, h1, h2, h3, h4, h6, h7⟩)

/-! ### `bindOutputCoords`, `unslicedDim`, and Copy-Edge Semantic Helpers -/

theorem bindOutputCoords_not_mem (env : Env) (dims : List Var) (c : Coord)
    {v : Var} (hNot : v ∉ dims) :
    bindOutputCoords env dims c v = env v := by
  unfold bindOutputCoords
  suffices ∀ (offset : Nat) (ds : List Var) (e : Env),
      v ∉ ds → (ds.zipIdx offset).foldl (fun e' (w, i) => e'.set w (.int (c.getD i 0))) e v = e v from
    this 0 dims env hNot
  intro offset ds
  induction ds generalizing offset with
  | nil => intro _ _; rfl
  | cons w rest ih =>
    intro e hnot
    have hne : v ≠ w := fun h => hnot (h ▸ List.mem_cons_self)
    have hnr : v ∉ rest := fun h => hnot (List.mem_cons_of_mem _ h)
    simp only [List.zipIdx_cons, List.foldl_cons]
    rw [ih (offset + 1) _ hnr, Env.set_ne e _ hne]

theorem bindOutputCoords_getElem (env : Env) {dims : List Var} (hnd : dims.Nodup) (c : Coord)
    {k : Nat} {v : Var} (hk : dims[k]? = some v) :
    bindOutputCoords env dims c v = some (.int (c.getD k 0)) := by
  unfold bindOutputCoords
  suffices ∀ (offset : Nat) (ds : List Var) (e : Env),
      ds.Nodup → ∀ (j : Nat), ds[j]? = some v →
      (ds.zipIdx offset).foldl (fun e' (w, i) => e'.set w (.int (c.getD i 0))) e v =
        some (.int (c.getD (offset + j) 0)) by
    simpa using this 0 dims env hnd k hk
  intro offset ds
  induction ds generalizing offset with
  | nil => intro _ _ j hj; simp at hj
  | cons w rest ih =>
    intro e hnd' j hj
    obtain ⟨hwNot, hndR⟩ := List.nodup_cons.mp hnd'
    simp only [List.zipIdx_cons, List.foldl_cons]
    cases j with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hj; subst hj
      have hRestPres : ∀ (off : Nat) (xs : List Var) (e' : Env),
          w ∉ xs → (xs.zipIdx off).foldl (fun e'' (u, i) => e''.set u (.int (c.getD i 0))) e' w = e' w := by
        intro off xs
        induction xs generalizing off with
        | nil => intro _ _; rfl
        | cons u ur ihu =>
          intro e' hnu
          simp only [List.zipIdx_cons, List.foldl_cons]
          rw [ihu (off + 1) _ (fun h => hnu (List.mem_cons_of_mem _ h)),
              Env.set_ne e' _ (fun h => by subst h; exact hnu List.mem_cons_self)]
      rw [hRestPres (offset + 1) rest _ hwNot]
      simp [Env.set]
    | succ j' =>
      simp only [List.getElem?_cons_succ] at hj
      have hEq : offset + (j' + 1) = offset + 1 + j' := by omega
      rw [hEq]
      exact ih (offset + 1) _ hndR j' hj

theorem dropSlicedCoords_of_all_none {slices : List (Option Expr)}
    (hAll : slices.all Option.isNone = true) (c : Coord) :
    dropSlicedCoords slices c = c := by
  unfold dropSlicedCoords
  suffices ∀ (k : Nat) (xs : Coord),
      (xs.zipIdx k).filterMap (fun (x, d) =>
        match slices[d]? with | some (some _) => none | _ => some x) = xs from this 0 c
  intro k xs
  induction xs generalizing k with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.zipIdx_cons, List.filterMap_cons]
    have hnone : (match slices[k]? with | some (some _) => (none : Option Int) | _ => some x) = some x := by
      cases hk : slices[k]? with
      | none => rfl
      | some s? =>
        have hs := List.all_eq_true.mp hAll s? (List.mem_of_getElem? hk)
        cases s? with
        | none => rfl
        | some _ => simp at hs
    rw [hnone]
    simpa using ih (k + 1)

/-- `unslicedDim` arithmetic: if `∀ d < k, unslicedDim slices d < rank` and `slices.length ≤ rank`,
    then `k ≤ rank - (slices.filter Option.isSome).length`. -/
theorem unslicedDim_bound_rank {slices : List (Option Expr)} {rank k : Nat}
    (hSLen : slices.length ≤ rank)
    (hUns : ∀ d < k, unslicedDim slices d < rank) :
    k ≤ rank - (slices.filter Option.isSome).length := by
  -- Prove exact formula: `unslicedDim slices d ≥ d + (#some in slices with idx ≤ unslicedDim slices d)`
  -- Even simpler: prove by induction on `xs` (generalizing starting index `off`) that for any `d`,
  -- `(xs.zipIdx off).foldl step d` is strictly monotone in `d`, and count how many indices `< rank`
  -- can NOT be hit (at least `(slices.filter Option.isSome).length`!).
  let step : Nat → Option Expr × Nat → Nat := fun od p => if p.2 ≤ od && p.1.isSome then od + 1 else od
  have hStepMono : ∀ (xs : List (Option Expr)) (off a b : Nat),
      a < b → (xs.zipIdx off).foldl step a < (xs.zipIdx off).foldl step b := by
    intro xs
    induction xs with
    | nil => intro _ _ _ h; exact h
    | cons s? rest ih =>
      intro off a b hab
      simp only [List.zipIdx_cons, List.foldl_cons]
      apply ih (off + 1)
      dsimp only [step]
      cases s? with
      | none => simp [hab]
      | some _ =>
        simp only [Option.isSome_some, Bool.and_true, decide_eq_true_eq]
        split <;> split <;> omega
  have hAvoids : ∀ (xs : List (Option Expr)) (off d : Nat),
      ∀ (j : Nat) (e : Expr), xs[j]? = some (some e) →
      (xs.zipIdx off).foldl step d ≠ off + j := by
    intro xs
    induction xs with
    | nil => intro _ _ j _ hj; simp at hj
    | cons s? rest ih =>
      intro off d j e hj
      simp only [List.zipIdx_cons, List.foldl_cons]
      have hGe : ∀ (ys : List (Option Expr)) (o0 x : Nat),
          x ≤ (ys.zipIdx o0).foldl step x := by
        intro ys; induction ys with
        | nil => intro _ _ ; exact Nat.le_refl _
        | cons s0 yr ihy =>
          intro o0 x
          simp only [List.zipIdx_cons, List.foldl_cons]
          have h1 : x ≤ step x (s0, o0) := by dsimp only [step]; split <;> omega
          exact Nat.le_trans h1 (ihy (o0 + 1) _)
      cases j with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hj; subst hj
        have hStepEq : step d (some e, off) = if off ≤ d then d + 1 else d := by
          simp [step]
        rw [hStepEq]
        by_cases hle : off ≤ d
        · simp only [hle, ↓reduceIte]
          have h1 := hGe rest (off + 1) (d + 1)
          omega
        · simp only [hle, ↓reduceIte]
          have hStay : ∀ (ys : List (Option Expr)) (o0 x : Nat),
              x < o0 → (ys.zipIdx o0).foldl step x = x := by
            intro ys; induction ys with
            | nil => intro _ _ _; rfl
            | cons s0 yr ihy =>
              intro o0 x hx
              simp only [List.zipIdx_cons, List.foldl_cons]
              have hStepEq' : step x (s0, o0) = x := by
                dsimp only [step]
                have hF : decide (o0 ≤ x) = false := decide_eq_false (by omega)
                simp [hF]
              rw [hStepEq']
              exact ihy (o0 + 1) x (by omega)
          rw [hStay rest (off + 1) d (by omega)]; omega
      | succ j' =>
        simp only [List.getElem?_cons_succ] at hj
        have hEq : off + (j' + 1) = off + 1 + j' := by omega
        rw [hEq]
        exact ih (off + 1) _ j' e hj
  let img : List Nat := (List.range k).map (unslicedDim slices)
  let slIdx : List Nat := (slices.zipIdx).filterMap fun (s?, i) => if s?.isSome then some i else none
  have hImgLen : img.length = k := by simp [img]
  have hSlLen : slIdx.length = (slices.filter Option.isSome).length := by
    suffices ∀ (xs : List (Option Expr)) (off : Nat),
        ((xs.zipIdx off).filterMap fun (s?, i) => if s?.isSome then some i else none).length =
        (xs.filter Option.isSome).length from this slices 0
    intro xs; induction xs with
    | nil => intro _; rfl
    | cons s? rest ih =>
      intro off
      cases s? <;> simp [ih (off + 1)]
  have hImgNd : img.Nodup := by
    apply nodup_map_of_inj _ List.nodup_range
    intro a b hab
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · exact Nat.ne_of_lt (hStepMono slices 0 a b hlt) hab
    · exact Nat.ne_of_gt (hStepMono slices 0 b a hgt) hab
  have hSlNd : slIdx.Nodup := by
    suffices ∀ (xs : List (Option Expr)) (off : Nat),
        ((xs.zipIdx off).filterMap fun (s?, i) => if s?.isSome then some i else none).Nodup ∧
        ∀ x ∈ (xs.zipIdx off).filterMap (fun (s?, i) => if s?.isSome then some i else none), off ≤ x from
      (this slices 0).1
    intro xs; induction xs with
    | nil => intro _; simp
    | cons s? rest ih =>
      intro off
      obtain ⟨hndR, hgeR⟩ := ih (off + 1)
      cases s? with
      | none =>
        refine ⟨by simpa using hndR, fun x hx => ?_⟩
        simp only [List.zipIdx_cons, List.filterMap_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at hx
        exact Nat.le_trans (Nat.le_succ off) (hgeR x hx)
      | some e =>
        simp only [List.zipIdx_cons, List.filterMap_cons, Option.isSome_some, ↓reduceIte]
        refine ⟨List.nodup_cons.mpr ⟨fun hmem => by have := hgeR off hmem; omega, hndR⟩, fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hr
        · exact Nat.le_refl _
        · exact Nat.le_trans (Nat.le_succ off) (hgeR x hr)
  have hDisj : ∀ a ∈ img, ∀ b ∈ slIdx, a ≠ b := by
    intro a ha b hb heq; subst heq
    obtain ⟨d, _, rfl⟩ := List.mem_map.mp ha
    obtain ⟨⟨s?, j⟩, hjMem, hjVal⟩ := List.mem_filterMap.mp hb
    obtain ⟨idx, hidx, hget⟩ := List.getElem_of_mem hjMem
    have hidx' : idx < slices.length := by simpa using hidx
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
    rcases hget with ⟨hsEq, hjEq⟩; simp at hjEq; subst hjEq
    cases hs : s? with
    | none => simp [hs] at hjVal
    | some e =>
      simp only [hs, Option.isSome_some, ↓reduceIte, Option.some.injEq] at hjVal
      have hGetS : slices[idx]? = some (some e) := by rw [List.getElem?_eq_getElem hidx', hsEq, hs]
      have hAvoid := hAvoids slices 0 d idx e hGetS
      exact hAvoid (by simpa [unslicedDim, step] using hjVal.symm)
  have hBothNd : (img ++ slIdx).Nodup := List.nodup_append.mpr ⟨hImgNd, hSlNd, hDisj⟩
  have hSubRange : ∀ x ∈ img ++ slIdx, x ∈ List.range rank := by
    intro x hx
    rw [List.mem_range]
    rcases List.mem_append.mp hx with h1 | h2
    · obtain ⟨d, hd, rfl⟩ := List.mem_map.mp h1
      exact hUns d (List.mem_range.mp hd)
    · obtain ⟨⟨s?, j⟩, hjMem, hjVal⟩ := List.mem_filterMap.mp h2
      obtain ⟨idx, hidx, hget⟩ := List.getElem_of_mem hjMem
      have hidx' : idx < slices.length := by simpa using hidx
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
      cases s? with
      | none => simp at hjVal
      | some _ => simp only [Option.isSome_some, ↓reduceIte, Option.some.injEq] at hjVal; omega
  have hNodupLenLe : ∀ {l₁ l₂ : List Nat}, l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length := by
    intro l₁; induction l₁ with
    | nil => intro _ _ _; simp
    | cons a rest ih =>
      intro l₂ hnd hsub
      obtain ⟨haNot, hndR⟩ := List.nodup_cons.mp hnd
      have haIn := hsub a List.mem_cons_self
      have hih := ih hndR (fun x hx => (List.mem_erase_of_ne (fun h => by subst h; exact haNot hx)).mpr (hsub x (List.mem_cons_of_mem _ hx)))
      have hleE : (l₂.erase a).length + 1 = l₂.length := by
        rw [List.length_erase_of_mem haIn]
        have := List.length_pos_of_mem haIn; omega
      simp only [List.length_cons]; omega
  have hLe := hNodupLenLe hBothNd hSubRange
  simp only [List.length_append, List.length_range, hImgLen, hSlLen] at hLe
  omega

/-- Unpack `extractSingleSlice rank slices = some (d, e)`. -/
theorem extractSingleSlice_spec {rank : Nat} {slices : List (Option Expr)} {d : Nat} {e : Expr}
    (h : extractSingleSlice rank slices = some (d, e)) :
    d < rank ∧ slices[d]? = some (some e) ∧
    ∀ (k : Nat) (s? : Option Expr), slices[k]? = some s? → k ≠ d → s? = none := by
  unfold extractSingleSlice at h
  cases hF : (slices.zipIdx).filterMap (fun (s?, d) => s?.map (d, ·)) with
  | nil => simp [hF] at h
  | cons p rest =>
    cases rest with
    | cons _ _ => simp [hF] at h
    | nil =>
      rcases p with ⟨d', e'⟩
      simp only [hF] at h
      split at h
      · rename_i hlt
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨hdeq, heeq⟩
        subst hdeq; subst heeq
        have hmem : (d', e') ∈ (slices.zipIdx).filterMap (fun (s?, d) => s?.map (d, ·)) := by
          rw [hF]; exact List.mem_cons_self
        obtain ⟨⟨s?, idx⟩, hmemZ, hmap⟩ := List.mem_filterMap.mp hmem
        cases s? with
        | none => simp at hmap
        | some e0 =>
          simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hmap
          rcases hmap with ⟨hidxEq, he0Eq⟩
          subst hidxEq; subst he0Eq
          obtain ⟨j, hj, hget⟩ := List.getElem_of_mem hmemZ
          have hj' : j < slices.length := by simpa using hj
          rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
          rcases hget with ⟨hsj, hjd⟩; simp only [Nat.zero_add] at hjd; subst hjd
          refine ⟨hlt, by rw [List.getElem?_eq_getElem hj', hsj], fun k sk hk hne => ?_⟩
          cases sk with
          | none => rfl
          | some ek =>
            have hkLt : k < slices.length := (List.getElem?_eq_some_iff.mp hk).1
            have hmemK : (some ek, k) ∈ slices.zipIdx := by
              rw [List.mem_iff_getElem]
              refine ⟨k, by simp [hkLt], ?_⟩
              rw [List.getElem_zipIdx]
              have hEq : slices[k] = some ek := Option.some.inj (by rw [← List.getElem?_eq_getElem hkLt, hk])
              simp [hEq]
            have hmemFK : (k, ek) ∈ (slices.zipIdx).filterMap (fun (s?, d) => s?.map (d, ·)) :=
              List.mem_filterMap.mpr ⟨(some ek, k), hmemK, rfl⟩
            rw [hF, List.mem_singleton, Prod.mk.injEq] at hmemFK
            exact absurd hmemFK.1 hne
      · simp at h

/-- Unpack `extractSingleCrop rank crop = some (d, lo, hi)`. -/
theorem extractSingleCrop_spec {rank : Nat} {crop : BoxExpr} {d : Nat} {lo hi : Expr}
    (h : extractSingleCrop rank crop = some (d, lo, hi)) :
    d < rank ∧ crop[d]? = some ⟨some lo, some hi⟩ ∧
    ∀ (k : Nat) (iv : IntervalExpr), crop[k]? = some iv → k ≠ d → isUnconstrainedInterval iv = true := by
  unfold extractSingleCrop at h
  cases hF : (crop.zipIdx).filter (fun (iv, _) => !isUnconstrainedInterval iv) with
  | nil => simp [hF] at h
  | cons p rest =>
    cases rest with
    | cons _ _ => simp [hF] at h
    | nil =>
      rcases p with ⟨iv0, d0⟩
      simp only [hF] at h
      split at h
      · rename_i hlt
        cases hm : iv0.min with
        | none => simp [hm] at h
        | some lo0 =>
          cases hM : iv0.max with
          | none => simp [hm, hM] at h
          | some hi0 =>
            simp only [hm, hM, Option.some.injEq, Prod.mk.injEq] at h
            rcases h with ⟨hdEq, hloEq, hhiEq⟩
            subst hdEq; subst hloEq; subst hhiEq
            have hmem : (iv0, d0) ∈ (crop.zipIdx).filter (fun (iv, _) => !isUnconstrainedInterval iv) := by
              rw [hF]; exact List.mem_cons_self
            have hmemZ := (List.mem_filter.mp hmem).1
            obtain ⟨j, hj, hget⟩ := List.getElem_of_mem hmemZ
            have hj' : j < crop.length := by simpa using hj
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
            rcases hget with ⟨h1, h2⟩; simp only [Nat.zero_add] at h2; subst h2
            have hivEq : iv0 = ⟨some lo0, some hi0⟩ := by cases iv0; simp_all
            refine ⟨hlt, by rw [List.getElem?_eq_getElem hj', h1, hivEq], fun k iv hk hne => ?_⟩
            by_contra hCon
            have hkLt : k < crop.length := (List.getElem?_eq_some_iff.mp hk).1
            have hmemK : (iv, k) ∈ crop.zipIdx := by
              rw [List.mem_iff_getElem]
              refine ⟨k, by simp [hkLt], ?_⟩
              rw [List.getElem_zipIdx]
              have hEq : crop[k] = iv := Option.some.inj (by rw [← List.getElem?_eq_getElem hkLt, hk])
              simp [hEq]
            have hmemFK : (iv, k) ∈ (crop.zipIdx).filter (fun (iv, _) => !isUnconstrainedInterval iv) :=
              List.mem_filter.mpr ⟨hmemK, by cases hc : isUnconstrainedInterval iv <;> simp_all⟩
            rw [hF, List.mem_singleton, Prod.mk.injEq] at hmemFK
            exact hne hmemFK.2
      · simp at h

/-- Semantic soundness of `edgeInputCropImplied`:
    whenever `edgeInputCropImplied o dstRank inp = true`, `inp.outputCrop` is pure,
    `c` satisfies `inp.outputCrop`, and `inp.bounds` evaluates to `cSrc` at `c`,
    then `inp.inputCrop` evaluates and contains `cSrc`. -/
theorem edgeInputCropImplied_sound {fnEnv : PureExprEnv} {ρ : Env}
    {o : FuncOutput} {dstRank : Nat} {inp : FuncInput}
    (hImp : edgeInputCropImplied o dstRank inp = true)
    (hDimsNd : o.dims.Nodup)
    (hPureOutCrop : ∀ iv ∈ inp.outputCrop,
      (∀ e, iv.min = some e → isPureExpr e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true))
    {outCropBox : List (Option Int × Option Int)} {c cSrc : Coord}
    (hOutCrop : evalPureBox fnEnv ρ inp.outputCrop = .ok outCropBox)
    (hInOut : MathBuf.CoordInOptBox outCropBox c)
    (hSrcEv : (inp.bounds.mapM fun iv =>
      match iv.min with
      | some e => (evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) e).toOption
      | none => none) = some cSrc) :
    ∃ inCropBox : List (Option Int × Option Int),
      evalPureBox fnEnv ρ inp.inputCrop = .ok inCropBox ∧
      MathBuf.CoordInOptBox inCropBox cSrc := by
  have hAllUncon : ∀ (box : BoxExpr), box.all isUnconstrainedInterval = true →
      ∃ eBox, evalPureBox fnEnv ρ box = .ok eBox ∧ ∀ x : Coord, MathBuf.CoordInOptBox eBox x := by
    intro box
    induction box with
    | nil =>
      intro _
      refine ⟨[], by simp [evalPureBox, pure, Except.pure], ?_⟩
      intro _ d lo? hi? h; simp at h
    | cons iv rest ih =>
      intro hall
      simp only [List.all_cons, Bool.and_eq_true] at hall
      have hIvU := hall.1
      unfold isUnconstrainedInterval at hIvU
      cases hm : iv.min with
      | some _ => simp [hm] at hIvU
      | none =>
        cases hM : iv.max with
        | some _ => simp [hm, hM] at hIvU
        | none =>
          obtain ⟨erest, heR, hContR⟩ := ih hall.2
          refine ⟨(none, none) :: erest, ?_, ?_⟩
          · unfold evalPureBox at heR ⊢
            simp only [List.mapM_cons, evalPureInterval, hm, hM, bind, Except.bind, pure, Except.pure]
            rw [heR]
          · intro x d lo? hi? hd
            cases d with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hd
              rcases hd with ⟨rfl, rfl⟩
              exact ⟨fun _ h => by simp at h, fun _ h => by simp at h⟩
            | succ d' =>
              simp only [List.getElem?_cons_succ] at hd
              have hTail : x.tail.getD d' 0 = x.getD (d' + 1) 0 := by cases x <;> rfl
              simpa [hTail] using hContR x.tail d' lo? hi? hd
  unfold edgeInputCropImplied at hImp
  by_cases hAllIC : inp.inputCrop.all isUnconstrainedInterval = true
  · obtain ⟨inB, he, hc⟩ := hAllUncon inp.inputCrop hAllIC
    exact ⟨inB, he, hc cSrc⟩
  · simp only [hAllIC, Bool.false_eq_true, ↓reduceIte] at hImp
    cases hExt : extractSingleCrop dstRank inp.outputCrop with
    | none => simp [hExt] at hImp
    | some trip =>
      rcases trip with ⟨d, lo, hi⟩
      simp only [hExt] at hImp
      cases hVd : o.dims[d]? with
      | none => simp [hVd] at hImp
      | some vd =>
        simp only [hVd, Bool.and_eq_true] at hImp
        rcases hImp with ⟨hSliceNone, hConcat⟩
        have hOutD : inp.outputCrop[d]? = some ⟨some lo, some hi⟩ := (extractSingleCrop_spec hExt).2.1
        unfold concatInputCropImplied at hConcat
        simp only [hAllIC, Bool.false_eq_true, ↓reduceIte] at hConcat
        split at hConcat
        · rename_i icIv dIn hiEnd bIv hInF hBIv
          simp only [Bool.and_eq_true, beq_iff_eq] at hConcat
          rcases hConcat with ⟨⟨⟨⟨⟨hdInEq, hLoNoDims⟩, hIcMin⟩, hIcMax⟩, hBMin⟩, _⟩
          subst hdInEq
          have hIcMinEq : icIv.min = some (.const 0) := optExprBeq_eq_true_imp hIcMin
          have hIcMaxEq : icIv.max = some (.binOp .sub (.binOp .sub hiEnd lo) (.const 1)) :=
            optExprBeq_eq_true_imp hIcMax
          have hBMinEq : bIv.min = some (.binOp .sub (.var vd) lo) :=
            optExprBeq_eq_true_imp hBMin
          have hPureOutD := hPureOutCrop _ (List.mem_of_getElem? hOutD)
          have hPureLo : isPureExpr lo = true := hPureOutD.1 lo rfl
          have hPureHiSub : isPureExpr (.binOp .sub hiEnd (.const 1)) = true := hPureOutD.2 _ rfl
          have hPureHiEnd : isPureExpr hiEnd = true := by
            simp only [isPureExpr, Bool.and_eq_true] at hPureHiSub; exact hPureHiSub.1
          have hMapMOk : ∀ {α β : Type} {g : α → Except EvalError β} {xs : List α} {ys : List β},
              xs.mapM g = .ok ys → ∀ (k : Nat) (a : α), xs[k]? = some a →
                ∃ b, ys[k]? = some b ∧ g a = .ok b := by
            intro α β g xs
            induction xs with
            | nil => intro ys _ k a hk; simp at hk
            | cons x xr ih =>
              intro ys h k a hk
              simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
              cases hx : g x with | error _ => simp [hx] at h | ok b0 =>
              simp only [hx] at h
              cases hxr : xr.mapM g with | error _ => simp [hxr] at h | ok bs =>
              simp only [hxr, Except.ok.injEq] at h; subst h
              cases k with
              | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk; exact ⟨b0, rfl, hx⟩
              | succ k' => simp only [List.getElem?_cons_succ] at hk; exact ih hxr k' a hk
          obtain ⟨oiOut, hOiOut, hEvOutD⟩ := hMapMOk hOutCrop dIn ⟨some lo, some (.binOp .sub hiEnd (.const 1))⟩ hOutD
          rcases oiOut with ⟨loOut?, hiOut?⟩
          obtain ⟨hEvLo', hEvHi'⟩ := (evalPureInterval_iff fnEnv ρ _ loOut? hiOut?).mp hEvOutD
          cases loOut? with
          | none => simp [OptEndpointEval] at hEvLo'
          | some vLo =>
            cases hiOut? with
            | none => simp [OptEndpointEval] at hEvHi'
            | some vHi =>
              dsimp only [OptEndpointEval] at hEvLo' hEvHi'
              have hEvHiEnd : ∃ vHiEnd : Int, evalPureInt fnEnv ρ hiEnd = .ok vHiEnd ∧ vHi = vHiEnd - 1 := by
                unfold evalPureInt at hEvHi'
                simp only [evalPureExpr, evalExpr, bind, Except.bind] at hEvHi'
                cases h1 : evalExpr fnEnv (fun _ => false) ρ {} hiEnd with
                | error _ => simp [h1, Except.map] at hEvHi'
                | ok p1 =>
                  rcases p1 with ⟨val1, st1⟩
                  simp only [h1] at hEvHi'
                  cases val1 with
                  | buf _ | ptr _ | task _ => simp [evalBinOp, Except.map] at hEvHi'
                  | int n1 =>
                    simp only [evalBinOp, evalIntBinOp, Except.map, Except.ok.injEq] at hEvHi'
                    refine ⟨n1, ?_, hEvHi'.symm⟩
                    simp [evalPureInt, evalPureExpr, h1, Except.map, bind, Except.bind]
              obtain ⟨vHiEnd, hHiEnd, hVHiEq⟩ := hEvHiEnd
              obtain ⟨hCLo, hCHi⟩ := hInOut dIn (some vLo) (some vHi) hOiOut
              have hCLo' : vLo ≤ c.getD dIn 0 := hCLo vLo rfl
              have hCHi' : c.getD dIn 0 ≤ vHiEnd - 1 := hVHiEq ▸ hCHi vHi rfl
              have hOptMapM : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
                  xs.mapM g = some ys → ∀ (k : Nat) (a : α), xs[k]? = some a →
                    ∃ b, ys[k]? = some b ∧ g a = some b := by
                intro α β g xs
                induction xs with
                | nil => intro ys _ k a hk; simp at hk
                | cons x xr ih =>
                  intro ys h k a hk
                  simp only [List.mapM_cons, bind, Option.bind, pure] at h
                  cases hx : g x with | none => simp [hx] at h | some b0 =>
                  simp only [hx] at h
                  cases hxr : xr.mapM g with | none => simp [hxr] at h | some bs =>
                  simp only [hxr, Option.some.injEq] at h; subst h
                  cases k with
                  | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk; exact ⟨b0, rfl, hx⟩
                  | succ k' => simp only [List.getElem?_cons_succ] at hk; exact ih hxr k' a hk
              obtain ⟨vSrcD, hCSrcD, hEvSrcD⟩ := hOptMapM hSrcEv dIn bIv hBIv
              rw [hBMinEq, dropSlicedCoords_of_all_none hSliceNone] at hEvSrcD
              have hVdVal : bindOutputCoords ρ o.dims c vd = some (.int (c.getD dIn 0)) :=
                bindOutputCoords_getElem ρ hDimsNd c hVd
              have hLoSame : evalPureInt fnEnv (bindOutputCoords ρ o.dims c) lo = .ok vLo := by
                have hAgreeLo : ∀ w, exprMentionsVar w lo = true →
                    bindOutputCoords ρ o.dims c w = ρ w := by
                  intro w hw
                  apply bindOutputCoords_not_mem
                  intro hmem
                  have hNo := List.all_eq_true.mp hLoNoDims w hmem
                  simp [hw] at hNo
                have hEq := evalPureExpr_agreeOn fnEnv lo hAgreeLo
                unfold evalPureInt at hEvLo' ⊢
                rw [hEq]; exact hEvLo'
              have hSubVal : evalPureInt fnEnv (bindOutputCoords ρ o.dims c) (.binOp .sub (.var vd) lo) =
                  .ok (c.getD dIn 0 - vLo) := by
                have heV : evalExpr fnEnv (fun _ => false) (bindOutputCoords ρ o.dims c) {} (.var vd) =
                    .ok (.int (c.getD dIn 0), {}) := by simp [evalExpr, hVdVal]
                have heL := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hPureLo hLoSame
                have heS := evalExpr_binOp_int (op := .sub) heV heL
                simp only [evalIntBinOp] at heS
                simp [evalPureInt, evalPureExpr, heS, Except.map, bind, Except.bind]
              simp only [hSubVal, Except.toOption, Option.some.injEq] at hEvSrcD
              have hCSrcGetD : cSrc.getD dIn 0 = c.getD dIn 0 - vLo := by
                simp [List.getD_eq_getElem?_getD, hCSrcD, ← hEvSrcD]
              have hInCropD : inp.inputCrop[dIn]? = some icIv := by
                have hmem : (icIv, dIn) ∈ (inp.inputCrop.zipIdx).filter (fun (iv, _) => !isUnconstrainedInterval iv) := by
                  rw [hInF]; exact List.mem_cons_self
                have hmemZ := (List.mem_filter.mp hmem).1
                obtain ⟨idx, hidx, hget⟩ := List.getElem_of_mem hmemZ
                have hidx' : idx < inp.inputCrop.length := by simpa using hidx
                rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
                rcases hget with ⟨h1, h2⟩; simp only [Nat.zero_add] at h2; subst h2
                rw [List.getElem?_eq_getElem hidx', h1]
              have hOtherUncon : ∀ (k : Nat) (iv : IntervalExpr),
                  inp.inputCrop[k]? = some iv → k ≠ dIn → isUnconstrainedInterval iv = true := by
                intro k iv hk hne
                by_contra hCon
                have hlt : k < inp.inputCrop.length := (List.getElem?_eq_some_iff.mp hk).1
                have hmemZ : (iv, k) ∈ inp.inputCrop.zipIdx := by
                  rw [List.mem_iff_getElem]
                  refine ⟨k, by simp [hlt], ?_⟩
                  rw [List.getElem_zipIdx]
                  have hEq : inp.inputCrop[k] = iv := Option.some.inj (by rw [← List.getElem?_eq_getElem hlt, hk])
                  simp [hEq]
                have hmemF : (iv, k) ∈ (inp.inputCrop.zipIdx).filter (fun (iv, _) => !isUnconstrainedInterval iv) :=
                  List.mem_filter.mpr ⟨hmemZ, by cases hc : isUnconstrainedInterval iv <;> simp_all⟩
                rw [hInF, List.mem_singleton, Prod.mk.injEq] at hmemF
                exact hne hmemF.2
              have hEvIcD : evalPureInterval fnEnv ρ icIv = .ok (some 0, some ((vHiEnd - vLo) - 1)) := by
                rw [evalPureInterval_iff]
                refine ⟨by simp [hIcMinEq, OptEndpointEval, evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind], ?_⟩
                rw [hIcMaxEq]; dsimp only [OptEndpointEval]
                have heH := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hPureHiEnd hHiEnd
                have heL := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hPureLo hEvLo'
                have heSub1 := evalExpr_binOp_int (op := .sub) heH heL
                have he1 : evalExpr fnEnv (fun _ => false) ρ {} (.const 1) = .ok (.int 1, {}) := by simp [evalExpr]
                have heSub2 := evalExpr_binOp_int (op := .sub) heSub1 he1
                simp only [evalIntBinOp] at heSub2
                simp [evalPureInt, evalPureExpr, heSub2, Except.map, bind, Except.bind]
              have hEvalAll : ∀ (k : Nat) (iv : IntervalExpr),
                  inp.inputCrop[k]? = some iv →
                  ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi ∧
                    (∀ lo', oi.1 = some lo' → lo' ≤ cSrc.getD k 0) ∧
                    (∀ hi', oi.2 = some hi' → cSrc.getD k 0 ≤ hi') := by
                intro k iv hk
                by_cases hkd : k = dIn
                · subst hkd
                  rw [hInCropD, Option.some.injEq] at hk; subst hk
                  refine ⟨(some 0, some ((vHiEnd - vLo) - 1)), hEvIcD, ?_, ?_⟩
                  · intro lo' h; simp only [Option.some.injEq] at h; subst h; rw [hCSrcGetD]; omega
                  · intro hi' h; simp only [Option.some.injEq] at h; subst h; rw [hCSrcGetD]; omega
                · have hun := hOtherUncon k iv hk hkd
                  unfold isUnconstrainedInterval at hun
                  cases hm : iv.min with
                  | some _ => simp [hm] at hun
                  | none =>
                    cases hM : iv.max with
                    | some _ => simp [hm, hM] at hun
                    | none =>
                      refine ⟨(none, none), ?_, by simp, by simp⟩
                      simp [evalPureInterval, hm, hM, bind, Except.bind]
              suffices ∀ (offset : Nat) (xs : BoxExpr),
                  (∀ (j : Nat) (iv : IntervalExpr), xs[j]? = some iv →
                    ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi ∧
                      (∀ lo', oi.1 = some lo' → lo' ≤ cSrc.getD (offset + j) 0) ∧
                      (∀ hi', oi.2 = some hi' → cSrc.getD (offset + j) 0 ≤ hi')) →
                  ∃ eBox, xs.mapM (evalPureInterval fnEnv ρ) = .ok eBox ∧
                    ∀ (j : Nat) (oi : Option Int × Option Int), eBox[j]? = some oi →
                      (∀ lo', oi.1 = some lo' → lo' ≤ cSrc.getD (offset + j) 0) ∧
                      (∀ hi', oi.2 = some hi' → cSrc.getD (offset + j) 0 ≤ hi') by
                obtain ⟨eBox, hEB, hContEB⟩ := this 0 inp.inputCrop (by simpa using hEvalAll)
                exact ⟨eBox, hEB, fun k lo? hi? hk => by simpa using hContEB k (lo?, hi?) hk⟩
              intro offset xs
              induction xs generalizing offset with
              | nil =>
                intro _
                exact ⟨[], by simp [pure, Except.pure], fun _ _ h => by simp at h⟩
              | cons iv rest ih =>
                intro hall
                obtain ⟨oi0, he0, hlo0, hhi0⟩ := hall 0 iv rfl
                obtain ⟨erest, heR, hcontR⟩ := ih (offset + 1) (fun j iv' hj => by
                  have hEq : offset + 1 + j = offset + (j + 1) := by omega
                  rw [hEq]; exact hall (j + 1) iv' (by simpa using hj))
                refine ⟨oi0 :: erest, ?_, ?_⟩
                · simp [List.mapM_cons, he0, heR, bind, Except.bind, pure, Except.pure]
                · intro j oi hj
                  cases j with
                  | zero =>
                    simp only [List.getElem?_cons_zero, Option.some.injEq] at hj; subst hj
                    exact ⟨hlo0, hhi0⟩
                  | succ j' =>
                    simp only [List.getElem?_cons_succ] at hj
                    have hEq : offset + (j' + 1) = offset + 1 + j' := by omega
                    rw [hEq]; exact hcontR j' oi hj
        · simp at hConcat

/-- Specification predicate for `classifyExtOutputCopy`. -/
def ClassifyExtCopyProp (o : FuncOutput) (rank : Nat) (inputs : List FuncInput) :
    ExtCopyCoverKind → Prop
  | .direct =>
    ∃ inp, inputs = [inp] ∧
      inp.outputCrop.all isUnconstrainedInterval = true ∧
      inp.outputSlice.all Option.isNone = true ∧
      inp.inputCrop.all isUnconstrainedInterval = true
  | .stackDim d sliceExprs =>
    d < rank ∧ inputs.length = sliceExprs.length ∧
    ∀ (i : Nat) (inp : FuncInput) (e : Expr), inputs[i]? = some inp → sliceExprs[i]? = some e →
      inp.outputCrop.all isUnconstrainedInterval = true ∧
      inp.inputCrop.all isUnconstrainedInterval = true ∧
      extractSingleSlice rank inp.outputSlice = some (d, e)
  | .concatDim d ranges =>
    d < rank ∧ inputs.length = ranges.length ∧
    ∃ vd, o.dims[d]? = some vd ∧
    ∀ (i : Nat) (inp : FuncInput) (r : Expr × Expr), inputs[i]? = some inp → ranges[i]? = some r →
      inp.outputSlice.all Option.isNone = true ∧
      extractSingleCrop rank inp.outputCrop = some (d, r.1, r.2) ∧
      concatInputCropImplied o.dims vd d r.1 r.2 inp = true

/-- Unpack `classifyExtOutputCopy o rank inputs = some cov`. -/
theorem classifyExtOutputCopy_spec {o : FuncOutput} {rank : Nat} {inputs : List FuncInput}
    {cov : ExtCopyCoverKind} (h : classifyExtOutputCopy o rank inputs = some cov) :
    ClassifyExtCopyProp o rank inputs cov := by
  have hMapMOpt : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
      xs.mapM g = some ys →
      xs.length = ys.length ∧ ∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → g a = some b := by
    intro α β g xs
    induction xs with
    | nil =>
      intro ys h0
      simp only [List.mapM_nil, pure, Option.some.injEq] at h0; subst h0
      exact ⟨rfl, fun _ _ _ h => by simp at h⟩
    | cons x xr ih =>
      intro ys h0
      simp only [List.mapM_cons, bind, Option.bind, pure] at h0
      cases hx : g x with | none => simp [hx] at h0 | some b0 =>
      simp only [hx] at h0
      cases hxr : xr.mapM g with | none => simp [hxr] at h0 | some bs =>
      simp only [hxr, Option.some.injEq] at h0; subst h0
      obtain ⟨hlr, hallr⟩ := ih hxr
      refine ⟨by simp [hlr], fun i a b ha hb => ?_⟩
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst ha; subst hb; exact hx
      | succ i' =>
        simp only [List.getElem?_cons_succ] at ha hb; exact hallr i' a b ha hb
  unfold classifyExtOutputCopy at h
  cases inputs with
  | nil => simp at h
  | cons inp0 rest =>
    cases rest with
    | nil =>
      by_cases hDir : (inp0.outputCrop.all isUnconstrainedInterval &&
          inp0.outputSlice.all Option.isNone && inp0.inputCrop.all isUnconstrainedInterval) = true
      · simp only [hDir, ↓reduceIte, Option.some.injEq] at h; subst h
        simp only [Bool.and_eq_true] at hDir
        exact ⟨inp0, rfl, hDir.1.1, hDir.1.2, hDir.2⟩
      · simp only [hDir, Bool.false_eq_true, ↓reduceIte] at h
        cases hS : extractSingleSlice rank inp0.outputSlice with
        | some p =>
          rcases p with ⟨d, e⟩
          simp only [hS] at h
          by_cases hOk : (inp0.outputCrop.all isUnconstrainedInterval &&
              inp0.inputCrop.all isUnconstrainedInterval) = true
          · simp only [hOk, ↓reduceIte, Option.some.injEq] at h; subst h
            simp only [Bool.and_eq_true] at hOk
            refine ⟨(extractSingleSlice_spec hS).1, rfl, fun i inp e' hi he => ?_⟩
            cases i with
            | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hi he; subst hi; subst he; exact ⟨hOk.1, hOk.2, hS⟩
            | succ _ => simp at hi
          · simp [hOk] at h
        | none =>
          simp only [hS] at h
          cases hC : extractSingleCrop rank inp0.outputCrop with
          | none => simp [hC] at h
          | some trip =>
            rcases trip with ⟨d, lo, hi⟩
            simp only [hC] at h
            cases hVd : o.dims[d]? with
            | none => simp [hVd] at h
            | some vd =>
              simp only [hVd] at h
              by_cases hOk : (inp0.outputSlice.all Option.isNone && concatInputCropImplied o.dims vd d lo hi inp0) = true
              · simp only [hOk, ↓reduceIte, Option.some.injEq] at h; subst h
                simp only [Bool.and_eq_true] at hOk
                refine ⟨(extractSingleCrop_spec hC).1, rfl, vd, hVd, fun i inp r hi' hr => ?_⟩
                cases i with
                | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hi' hr; subst hi'; subst hr; exact ⟨hOk.1, hC, hOk.2⟩
                | succ _ => simp at hi'
              · simp [hOk] at h
    | cons inp1 rest2 =>
      dsimp only at h
      cases hS : extractSingleSlice rank inp0.outputSlice with
      | some p =>
        rcases p with ⟨d, _⟩
        simp only [hS] at h
        obtain ⟨es, hM, hEq⟩ := Option.map_eq_some_iff.mp h
        subst hEq
        obtain ⟨hlen, hall⟩ := hMapMOpt hM
        refine ⟨(extractSingleSlice_spec hS).1, hlen, fun i inp e hi he => ?_⟩
        have hg := hall i inp e hi he
        by_cases hOk : (inp.outputCrop.all isUnconstrainedInterval && inp.inputCrop.all isUnconstrainedInterval) = true
        · simp only [hOk, ↓reduceIte] at hg
          simp only [Bool.and_eq_true] at hOk
          cases hSi : extractSingleSlice rank inp.outputSlice with
          | none => simp [hSi] at hg
          | some q =>
            rcases q with ⟨d', e'⟩
            simp only [hSi] at hg
            by_cases hdd : (d' == d) = true
            · simp only [hdd, ↓reduceIte, Option.some.injEq] at hg; subst hg
              have hdEq : d' = d := beq_iff_eq.mp hdd; subst hdEq
              exact ⟨hOk.1, hOk.2, rfl⟩
            · simp [hdd] at hg
        · simp [hOk] at hg
      | none =>
        simp only [hS] at h
        cases hC : extractSingleCrop rank inp0.outputCrop with
        | none => simp [hC] at h
        | some trip =>
          rcases trip with ⟨d, _, _⟩
          simp only [hC] at h
          cases hVd : o.dims[d]? with
          | none => simp [hVd] at h
          | some vd =>
            simp only [hVd] at h
            obtain ⟨rs, hM, hEq⟩ := Option.map_eq_some_iff.mp h
            subst hEq
            obtain ⟨hlen, hall⟩ := hMapMOpt hM
            refine ⟨(extractSingleCrop_spec hC).1, hlen, vd, hVd, fun i inp r hi hr => ?_⟩
            have hg := hall i inp r hi hr
            by_cases hSl : inp.outputSlice.all Option.isNone = true
            · simp only [hSl, ↓reduceIte] at hg
              cases hCi : extractSingleCrop rank inp.outputCrop with
              | none => simp [hCi] at hg
              | some q =>
                rcases q with ⟨d', lo', hi'⟩
                simp only [hCi] at hg
                by_cases hOk : (d' == d && concatInputCropImplied o.dims vd d lo' hi' inp) = true
                · simp only [hOk, ↓reduceIte, Option.some.injEq] at hg; subst hg
                  simp only [Bool.and_eq_true, beq_iff_eq] at hOk
                  rcases hOk with ⟨rfl, hImp⟩
                  exact ⟨hSl, rfl, hImp⟩
                · simp [hOk] at hg
            · simp [hSl] at hg

/-! ### Stage 3b View Lemmas: Bijective `transpose`, `.sliceView` Bridge, and `.shiftedMakeBuffer` -/

/-- Inverse coordinate mapping of a `transpose` view (`c_parent[pd] = c_child[cd]` where `perm[cd] = some pd`).
    Matches `evalEdgeMap` for `.transposeView perm _`. -/
def transposeInvCoord (r : Nat) (perm : List (Option Nat)) (c : Coord) : Coord :=
  (List.range r).map fun pd =>
    match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
    | some (_, cd) => c.getD cd 0
    | none => 0

theorem transposeInvCoord_length (r : Nat) (perm : List (Option Nat)) (c : Coord) :
    (transposeInvCoord r perm c).length = r := by
  simp [transposeInvCoord]

private theorem zipIdx_nodup {α : Type _} (l : List α) (n : Nat) : (l.zipIdx n).Nodup := by
  have hGe : ∀ (xs : List α) (m : Nat) (p : α × Nat), p ∈ xs.zipIdx m → m ≤ p.2 := by
    intro xs; induction xs with
    | nil => intro _ _ hp; simp at hp
    | cons x xr ih =>
      intro m p hp
      simp only [List.zipIdx_cons, List.mem_cons] at hp
      rcases hp with rfl | hmem
      · exact Nat.le_refl _
      · have := ih (m + 1) p hmem; omega
  induction l generalizing n with
  | nil => simp
  | cons x xr ih =>
    simp only [List.zipIdx_cons]
    refine List.nodup_cons.mpr ⟨fun hmem => ?_, ih (n + 1)⟩
    have := hGe xr (n + 1) (x, n) hmem; omega

private theorem dropTrailingBroadcasts_prefix_props (xs : List DimVal) :
    (dropTrailingBroadcasts xs).length ≤ xs.length ∧
    (∀ i < (dropTrailingBroadcasts xs).length, (dropTrailingBroadcasts xs)[i]? = xs[i]?) ∧
    (∀ i, (dropTrailingBroadcasts xs).length ≤ i → i < xs.length →
      ∃ d, xs[i]? = some d ∧ d.stride = 0) := by
  have hRev : ∀ (ys : List DimVal),
      (ys.dropWhile DimVal.isBroadcast).length ≤ ys.length ∧
      (∀ j < (ys.dropWhile DimVal.isBroadcast).length,
        (ys.dropWhile DimVal.isBroadcast)[j]? =
          ys[j + (ys.length - (ys.dropWhile DimVal.isBroadcast).length)]?) ∧
      (∀ j < ys.length - (ys.dropWhile DimVal.isBroadcast).length,
        ∃ d, ys[j]? = some d ∧ d.stride = 0) := by
    intro ys; induction ys with
    | nil => simp
    | cons y yr ih =>
      rw [List.dropWhile_cons]
      cases hy : y.isBroadcast with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine ⟨Nat.le_refl _, fun _ _ => by simp, fun _ hj => by simp at hj⟩
      | true =>
        simp only [↓reduceIte]
        have hy0 : y.stride = 0 := by simp only [DimVal.isBroadcast, Bool.and_eq_true, beq_iff_eq] at hy; exact hy.2
        obtain ⟨hL, hG, hZ⟩ := ih
        refine ⟨by simp; omega, fun j hj => ?_, fun j hj => ?_⟩
        · have hIdx : j + ((y :: yr).length - (yr.dropWhile DimVal.isBroadcast).length) =
              (j + (yr.length - (yr.dropWhile DimVal.isBroadcast).length)) + 1 := by
            simp only [List.length_cons]; omega
          rw [hIdx, List.getElem?_cons_succ]; exact hG j hj
        · cases j with
          | zero => exact ⟨y, rfl, hy0⟩
          | succ j' => exact hZ j' (by simp at hj; omega)
  unfold dropTrailingBroadcasts
  obtain ⟨hL, hG, hZ⟩ := hRev xs.reverse
  have hRLen : xs.reverse.length = xs.length := List.length_reverse
  rw [hRLen] at hL hG hZ
  set dw := xs.reverse.dropWhile DimVal.isBroadcast
  have hDwRevLen : dw.reverse.length = dw.length := List.length_reverse
  refine ⟨by rw [hDwRevLen]; exact hL, fun i hi => ?_, fun i hGe hi => ?_⟩
  · have hiDw : i < dw.length := hDwRevLen ▸ hi
    rw [List.getElem?_reverse hiDw]
    have hj : dw.length - 1 - i < dw.length := by omega
    rw [hG _ hj, List.getElem?_reverse (by omega)]
    congr 1; omega
  · have hGeDw : dw.length ≤ i := hDwRevLen ▸ hGe
    have hj : xs.length - 1 - i < xs.length - dw.length := by omega
    obtain ⟨d, hd, hs0⟩ := hZ _ hj
    rw [List.getElem?_reverse (by omega)] at hd
    exact ⟨d, by simpa [show xs.length - 1 - (xs.length - 1 - i) = i by omega] using hd, hs0⟩

theorem isBijectivePerm_props {r : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm r perm = true) :
    perm.length = r ∧
    (∀ k < r, ∃! i, i < r ∧ perm[i]? = some (some k)) ∧
    (∀ i < r, ∃ k < r, perm[i]? = some (some k)) := by
  unfold isBijectivePerm at hBij
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at hBij
  rcases hBij with ⟨hLen, ⟨⟨hIdxsLen, hIdxsLt⟩, hEraseLen⟩⟩
  set idxs := perm.filterMap id
  have hAllSome : ∀ (ps : List (Option Nat)), (ps.filterMap id).length = ps.length →
      (∀ i < ps.length, ∃ k, ps[i]? = some (some k) ∧ (ps.filterMap id)[i]? = some k) := by
    intro ps; induction ps with
    | nil => intro _ i hi; simp at hi
    | cons p rest ih =>
      intro hEq
      have hFmLe : ∀ (l : List (Option Nat)), (l.filterMap id).length ≤ l.length := by
        intro l; induction l with
        | nil => simp
        | cons x lr ihl => cases x <;> simp <;> omega
      cases p with
      | none =>
        simp only [List.filterMap_cons, id_eq, List.length_cons] at hEq
        have := hFmLe rest; omega
      | some k =>
        simp only [List.filterMap_cons, id_eq, List.length_cons, Nat.add_right_cancel_iff] at hEq
        intro i hi
        cases i with
        | zero => exact ⟨k, rfl, rfl⟩
        | succ i' => exact ih hEq i' (by simpa using hi)
  have hEachSome : ∀ i < r, ∃ k, perm[i]? = some (some k) ∧ idxs[i]? = some k :=
    fun i hi => hAllSome perm (hIdxsLen.trans hLen.symm) i (hLen.symm ▸ hi)
  have hEach : ∀ i < r, ∃ k < r, perm[i]? = some (some k) := by
    intro i hi
    obtain ⟨k, hpk, hik⟩ := hEachSome i hi
    exact ⟨k, hIdxsLt k (List.mem_of_getElem? hik), hpk⟩
  have hEraseNodup : ∀ (l : List Nat), l.eraseDups.length = l.length → l.Nodup := by
    intro l hEq
    have hSub : ∀ (xs acc : List Nat), (List.eraseDupsBy.loop (· == ·) xs acc).length ≤ xs.length + acc.length := by
      intro xs; induction xs with
      | nil => intro acc; simp [List.eraseDupsBy.loop]
      | cons x xr ih =>
        intro acc; simp only [List.eraseDupsBy.loop]; split
        · have := ih acc; simp only [List.length_cons]; omega
        · have := ih (x :: acc); simp only [List.length_cons] at this ⊢; omega
    have hLoopNd : ∀ (xs acc : List Nat), acc.Nodup →
        (List.eraseDupsBy.loop (· == ·) xs acc).length = xs.length + acc.length →
        xs.Nodup ∧ ∀ x ∈ xs, x ∉ acc := by
      intro xs; induction xs with
      | nil => intro acc _ _; exact ⟨List.nodup_nil, fun _ h => by simp at h⟩
      | cons x xr ih =>
        intro acc hAccNd hLenL
        simp only [List.eraseDupsBy.loop] at hLenL
        split at hLenL
        · have := hSub xr acc; simp only [List.length_cons] at hLenL; omega
        · rename_i hNotIn
          have hxNotAcc : x ∉ acc := by
            intro hmem
            have : acc.any (fun a => x == a) = true := List.any_eq_true.mpr ⟨x, hmem, beq_self_eq_true x⟩
            rw [this] at hNotIn; cases hNotIn
          have hStep := ih (x :: acc) (List.nodup_cons.mpr ⟨hxNotAcc, hAccNd⟩) (by
            simp only [List.length_cons] at hLenL ⊢; omega)
          refine ⟨List.nodup_cons.mpr ⟨fun hmem => hStep.2 x hmem List.mem_cons_self, hStep.1⟩,
            fun y hy => ?_⟩
          rcases List.mem_cons.mp hy with rfl | hmem
          · exact hxNotAcc
          · intro hyAcc; exact hStep.2 y hmem (List.mem_cons_of_mem _ hyAcc)
    exact (hLoopNd l [] List.nodup_nil (by simpa [List.eraseDups, List.eraseDupsBy] using hEq)).1
  have hIdxsNd : idxs.Nodup := hEraseNodup idxs (hEraseLen.trans hIdxsLen.symm)
  have hCard : ∀ (l₁ l₂ : List Nat), l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length := by
    intro l₁; induction l₁ with
    | nil => intros; simp
    | cons a r' ih' =>
      intro l₂ hnd hsub
      obtain ⟨haNot, hndR⟩ := List.nodup_cons.mp hnd
      have haMem : a ∈ l₂ := hsub a List.mem_cons_self
      have h1 := ih' (l₂.erase a) hndR (fun x hx =>
        (List.mem_erase_of_ne (fun (h : x = a) => haNot (h ▸ hx))).mpr (hsub x (List.mem_cons_of_mem _ hx)))
      have h2 : (l₂.erase a).length + 1 = l₂.length := by
        rw [List.length_erase_of_mem haMem]; have := List.length_pos_of_mem haMem; omega
      simp only [List.length_cons]; omega
  have hMemAll : ∀ k < r, k ∈ idxs := by
    intro k hk
    by_contra hNot
    have hSubErase : ∀ x ∈ idxs, x ∈ (List.range r).erase k := fun x hx =>
      (List.mem_erase_of_ne (fun (hEq : x = k) => hNot (hEq ▸ hx))).mpr (List.mem_range.mpr (hIdxsLt x hx))
    have hLe := hCard idxs ((List.range r).erase k) hIdxsNd hSubErase
    rw [hIdxsLen, List.length_erase_of_mem (List.mem_range.mpr hk), List.length_range] at hLe
    omega
  have hUniq : ∀ k < r, ∃! i, i < r ∧ perm[i]? = some (some k) := by
    intro k hk
    obtain ⟨i, hi, hik⟩ := List.getElem_of_mem (hMemAll k hk)
    have hiR : i < r := hIdxsLen ▸ hi
    obtain ⟨k', hpk', hik'⟩ := hEachSome i hiR
    rw [List.getElem?_eq_getElem hi, hik, Option.some.injEq] at hik'
    subst k'
    refine ⟨i, ⟨hiR, hpk'⟩, fun j ⟨hjR, hpj⟩ => ?_⟩
    obtain ⟨kj, hpkj, hij⟩ := hEachSome j hjR
    rw [hpj, Option.some.injEq, Option.some.injEq] at hpkj; subst kj
    have hNodupInj : ∀ (l : List Nat), l.Nodup → ∀ (a b : Nat), a < l.length → b < l.length →
        l[a]? = l[b]? → a = b := by
      intro l; induction l with
      | nil => intro _ a _ ha; simp at ha
      | cons x xr ihl =>
        intro hnd a b ha hb hEq
        obtain ⟨hxNot, hndR⟩ := List.nodup_cons.mp hnd
        cases a with
        | zero =>
          cases b with
          | zero => rfl
          | succ b' =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ] at hEq
            exact absurd (List.mem_of_getElem? hEq.symm) hxNot
        | succ a' =>
          cases b with
          | zero =>
            simp only [List.getElem?_cons_zero, List.getElem?_cons_succ] at hEq
            exact absurd (List.mem_of_getElem? hEq) hxNot
          | succ b' =>
            simp only [List.getElem?_cons_succ] at hEq
            exact congrArg Nat.succ (ihl hndR a' b' (by simpa using ha) (by simpa using hb) hEq)
    exact hNodupInj idxs hIdxsNd j i (by omega) hi (by rw [hij, List.getElem?_eq_getElem hi, hik])
  exact ⟨hLen, hUniq, hEach⟩

theorem transposeInvCoord_getD_of_perm {r i k : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm r perm = true) (hi : i < r) (hk : k < r)
    (hp : perm[i]? = some (some k)) (c : Coord) :
    (transposeInvCoord r perm c).getD k 0 = c.getD i 0 := by
  obtain ⟨hLen, hUniq, _⟩ := isBijectivePerm_props hBij
  simp only [transposeInvCoord, List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_range hk, Option.map_some, Option.getD_some]
  cases hf : (perm.zipIdx).find? (fun (p?, _) => p? == some k) with
  | none =>
    have hAll := List.find?_eq_none.mp hf (some k, i) (by
      have hiL : i < (perm.zipIdx).length := by simp [hLen, hi]
      have hG : (perm.zipIdx)[i] = (some k, i) := by
        rw [List.getElem_zipIdx]
        exact Prod.ext (Option.some.inj ((List.getElem?_eq_getElem (by omega)).symm.trans hp)) (by omega)
      rw [← hG]; exact List.getElem_mem hiL)
    simp at hAll
  | some q =>
    rcases q with ⟨p?, cd⟩
    have hPred := List.find?_some hf; simp only [beq_iff_eq] at hPred; subst p?
    have hMem := List.mem_of_find?_eq_some hf
    obtain ⟨j, hj, hGj⟩ := List.getElem_of_mem hMem
    have hjL : j < perm.length := by simpa using hj
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hGj
    have hCdEq : cd = j := by omega
    subst cd
    have hjP : perm[j]? = some (some k) := by rw [List.getElem?_eq_getElem hjL, hGj.1]
    obtain ⟨u, _, hu⟩ := hUniq k hk
    have hEq : j = i := (hu j ⟨by omega, hjP⟩).trans (hu i ⟨hi, hp⟩).symm
    subst hEq; rfl

theorem transpose_nonBroadcast_props {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hBij : isBijectivePerm r perm = true) :
    (b.transpose perm).backing = b.backing ∧
    (b.transpose perm).elemSize = b.elemSize ∧
    (b.transpose perm).rank = r ∧
    NonBroadcast (b.transpose perm) ∧
    (∀ i < r, ∀ k, perm[i]? = some (some k) → (b.transpose perm).dims[i]? = b.dims[k]?) := by
  obtain ⟨hLen, _, hEach⟩ := isBijectivePerm_props hBij
  have hRawLen : (perm.map fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast).length = r := by
    simp [hLen]
  have hRawNb : ∀ d ∈ perm.map (fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast), d.stride ≠ 0 := by
    intro d hd
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
    have hiR : i < r := by simpa [hLen] using hi
    obtain ⟨k, hk, hpk⟩ := hEach i hiR
    have hpi : perm[i]'(by omega) = some k := Option.some.inj ((List.getElem?_eq_getElem (by omega)).symm.trans hpk)
    simp only [List.getElem_map, hpi]
    have hkB : k < b.dims.length := by rw [← BufferVal.rank, hRank]; exact hk
    have hDimK : b.dim k = b.dims[k] := by simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hkB]
    rw [hDimK]; exact hNb b.dims[k] (List.getElem_mem hkB)
  have hDimsEq : (b.transpose perm).dims =
      perm.map (fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast) := by
    unfold BufferVal.transpose
    dsimp only
    exact dropTrailingBroadcasts_of_all_nonzero hRawNb
  refine ⟨rfl, rfl, ?_, ?_, ?_⟩
  · unfold BufferVal.rank; rw [hDimsEq, hRawLen]
  · unfold NonBroadcast; rw [hDimsEq]; exact hRawNb
  · intro i hi k hpk
    rw [hDimsEq, List.getElem?_map, hpk]
    obtain ⟨k', hk', hpk'⟩ := hEach i hi
    rw [hpk, Option.some.injEq, Option.some.injEq] at hpk'; subst k'
    have hkB : k < b.dims.length := by rw [← BufferVal.rank, hRank]; exact hk'
    simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hkB]

theorem axisExpr_composeTranspose_eval_bijective {r : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm r perm = true) (ae : AxisExpr) (defFn : Nat → Int) (c : Coord)
    (hRange : ∀ p ∈ ae.terms, p.1 < r) :
    (ae.composeTranspose perm defFn).eval c = ae.eval (transposeInvCoord r perm c) := by
  obtain ⟨hLen, hUniq, _⟩ := isBijectivePerm_props hBij
  have hMatch : ∀ (k : Nat) (s : Int), k < r →
      ∃ i < r, perm[i]? = some (some k) ∧
        ((perm.zipIdx).filterMap fun (p, newIdx) => if p == some k then some (newIdx, s) else none) = [(i, s)] := by
    intro k s hk
    obtain ⟨i, ⟨hi, hpi⟩, hiU⟩ := hUniq k hk
    refine ⟨i, hi, hpi, ?_⟩
    set xs := (perm.zipIdx).filterMap fun (p, newIdx) => if p == some k then some (newIdx, s) else none
    have hMem : ∀ q ∈ xs, q = (i, s) := by
      intro q hq; rw [List.mem_filterMap] at hq
      rcases hq with ⟨⟨p?, idx⟩, hmem, hEq⟩
      by_cases hBeq : (p? == some k) = true
      · simp only [hBeq, ↓reduceIte, Option.some.injEq] at hEq; subst q
        have hP : p? = some k := beq_iff_eq.mp hBeq; subst p?
        obtain ⟨j, hj, hGj⟩ := List.getElem_of_mem hmem
        have hjL : j < perm.length := by simpa using hj
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hGj
        have hIdxEq : idx = j := by omega
        subst idx
        have hEqI : j = i := hiU j ⟨by omega, by rw [List.getElem?_eq_getElem hjL, hGj.1]⟩
        subst hEqI; rfl
      · simp only [hBeq, Bool.false_eq_true, ↓reduceIte] at hEq; cases hEq
    have hIn : (i, s) ∈ xs := by
      rw [List.mem_filterMap]
      refine ⟨(some k, i), ?_, by simp⟩
      have hiL : i < (perm.zipIdx).length := by simp [hLen, hi]
      have hG : (perm.zipIdx)[i] = (some k, i) := by
        rw [List.getElem_zipIdx]
        exact Prod.ext (Option.some.inj ((List.getElem?_eq_getElem (by omega)).symm.trans hpi)) (by omega)
      rw [← hG]; exact List.getElem_mem hiL
    have hNd : xs.Nodup := by
      have hZNd : (perm.zipIdx).Nodup := zipIdx_nodup perm 0
      have hFmNd : ∀ (l : List (Option Nat × Nat)), l.Nodup →
          (l.filterMap fun (p, newIdx) => if p == some k then some (newIdx, s) else none).Nodup := by
        intro l; induction l with
        | nil => intro _; simp
        | cons x lr ih =>
          intro hnd; obtain ⟨hxNot, hndR⟩ := List.nodup_cons.mp hnd
          rcases x with ⟨p?, idx⟩
          simp only [List.filterMap_cons]
          by_cases hEq : (p? == some k) = true
          · simp only [hEq, ↓reduceIte]
            have hp := beq_iff_eq.mp hEq; subst p?
            refine List.nodup_cons.mpr ⟨fun hmem => ?_, ih hndR⟩
            rw [List.mem_filterMap] at hmem; rcases hmem with ⟨⟨p2, idx2⟩, hm2, heq2⟩
            by_cases h2 : (p2 == some k) = true
            · simp only [h2, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at heq2
              have hp2 := beq_iff_eq.mp h2; subst p2
              rcases heq2 with ⟨rfl, _⟩; exact hxNot hm2
            · simp only [h2, Bool.false_eq_true, ↓reduceIte] at heq2; cases heq2
          · simp only [hEq, Bool.false_eq_true, ↓reduceIte]; exact ih hndR
      exact hFmNd _ hZNd
    cases hxs : xs with
    | nil => rw [hxs] at hIn; simp at hIn
    | cons a rest =>
      have ha : a = (i, s) := hMem a (by rw [hxs]; exact List.mem_cons_self)
      subst ha
      cases rest with
      | nil => rfl
      | cons b rest' =>
        rw [hxs] at hNd
        have hb : b = (i, s) := hMem b (by rw [hxs]; exact List.mem_cons_of_mem _ List.mem_cons_self)
        subst hb; exact absurd List.mem_cons_self (List.nodup_cons.mp hNd).1
  unfold AxisExpr.composeTranspose
  suffices ∀ (ts : List (Nat × Int)) (acc : AxisExpr),
      (∀ p ∈ ts, p.1 < r) →
      (ts.foldl (fun acc (k, s) =>
        let matchingNew := (perm.zipIdx).filterMap fun (p, newIdx) =>
          if p == some k then some (newIdx, s) else none
        if matchingNew.isEmpty then { acc with offset := acc.offset + s * defFn k }
        else { acc with terms := acc.terms ++ matchingNew }) acc).eval c =
      acc.eval c + ts.foldl (fun s0 (k, s) => s0 + s * (transposeInvCoord r perm c).getD k 0) 0 by
    have hMain := this ae.terms ⟨ae.offset, []⟩ hRange
    simpa [AxisExpr.eval] using hMain
  intro ts; induction ts with
  | nil => intro acc _; simp
  | cons t tr ih =>
    intro acc hts
    rcases t with ⟨k, s⟩
    have hk : k < r := hts (k, s) List.mem_cons_self
    obtain ⟨i, hi, hpi, hM⟩ := hMatch k s hk
    simp only [List.foldl_cons, hM, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
    rw [ih _ (fun p hp => hts p (List.mem_cons_of_mem _ hp))]
    have hEvalApp : ({ acc with terms := acc.terms ++ [(i, s)] } : AxisExpr).eval c =
        acc.eval c + s * c.getD i 0 := by
      simp [AxisExpr.eval, List.foldl_append]; omega
    have hShift : ∀ (xs : List (Nat × Int)) (init : Int),
        xs.foldl (fun s0 (j, w) => s0 + w * (transposeInvCoord r perm c).getD j 0) init =
        init + xs.foldl (fun s0 (j, w) => s0 + w * (transposeInvCoord r perm c).getD j 0) 0 := by
      intro xs; induction xs with
      | nil => intro _; simp
      | cons x xr ihx =>
        intro init; rcases x with ⟨j, w⟩
        simp only [List.foldl_cons]; rw [ihx (init + w * _), ihx (0 + w * _)]; omega
    rw [hEvalApp, hShift tr (0 + s * (transposeInvCoord r perm c).getD k 0),
        transposeInvCoord_getD_of_perm hBij hi hk hpi c]
    omega

theorem transpose_toAllocCoord_of_nonBroadcast {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hCM : CoordMapInRange b)
    (hBij : isBijectivePerm r perm = true) (c : Coord) :
    (b.transpose perm).toAllocCoord c = b.toAllocCoord (transposeInvCoord r perm c) := by
  obtain ⟨_, _, hTRank, _, _⟩ := transpose_nonBroadcast_props hNb hRank hBij
  obtain ⟨hLen, _, _⟩ := isBijectivePerm_props hBij
  have hTake : perm.take (b.transpose perm).dims.length = perm := by
    have hL : (b.transpose perm).dims.length = r := hTRank
    rw [hL, ← hLen, List.take_length]
  unfold BufferVal.toAllocCoord CoordMap.eval
  have hCMT : (b.transpose perm).coordMap = b.coordMap.composeTranspose perm
      (fun k => let dk := b.dim k; if dk.stride == 0 || dk.foldFactor > 0 then 0 else dk.min) :=
    congrArg (fun p => b.coordMap.composeTranspose p _) hTake
  rw [hCMT, CoordMap.composeTranspose, List.map_map]
  apply List.map_congr_left
  intro ae hae
  exact axisExpr_composeTranspose_eval_bijective hBij ae _ c (fun p hp => hRank ▸ hCM ae hae p hp)

theorem transpose_containsCoord_iff {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hRank : b.rank ≤ r) (hBij : isBijectivePerm r perm = true) (c : Coord) :
    (b.transpose perm).ContainsCoord c ↔ b.ContainsCoord (transposeInvCoord r perm c) := by
  obtain ⟨hLen, hUniq, hEach⟩ := isBijectivePerm_props hBij
  set rawDims := perm.map fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast
  set finalDims := dropTrailingBroadcasts rawDims
  obtain ⟨hFLen, hFGet, hFDrop⟩ := dropTrailingBroadcasts_prefix_props rawDims
  have hFLen' : finalDims.length ≤ rawDims.length := hFLen
  have hRawLen : rawDims.length = r := by simp [rawDims, hLen]
  constructor
  · intro hc k dk hdk
    have hkB : k < b.dims.length := (List.getElem?_eq_some_iff.mp hdk).1
    have hkR : k < r := Nat.lt_of_lt_of_le hkB hRank
    obtain ⟨i, ⟨hi, hpi⟩, _⟩ := hUniq k hkR
    rw [transposeInvCoord_getD_of_perm hBij hi hkR hpi c]
    have hRawI : rawDims[i]? = some dk := by
      simp only [rawDims, List.getElem?_map, hpi, Option.map_some]
      simp [BufferVal.dim, List.getD_eq_getElem?_getD, hdk]
    by_cases hLt : i < finalDims.length
    · have hFI : (b.transpose perm).dims[i]? = some dk := by
        change finalDims[i]? = some dk; rw [hFGet i hLt, hRawI]
      exact hc i dk hFI
    · obtain ⟨d', hd', hs0⟩ := hFDrop i (Nat.le_of_not_lt hLt) (by omega)
      rw [hRawI, Option.some.injEq] at hd'; subst d'
      exact Or.inl hs0
  · intro hc i di hdi
    have hiF : i < finalDims.length := (List.getElem?_eq_some_iff.mp hdi).1
    have hiR : i < r := by omega
    obtain ⟨k, hkR, hpi⟩ := hEach i hiR
    have hRawI : rawDims[i]? = some di := (hFGet i hiF).symm.trans hdi
    simp only [rawDims, List.getElem?_map, hpi, Option.map_some, Option.some.injEq] at hRawI
    rw [← transposeInvCoord_getD_of_perm hBij hiR hkR hpi c]
    by_cases hkB : k < b.dims.length
    · have hDimK : b.dim k = b.dims[k] := by
        simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hkB]
      rw [hDimK] at hRawI; subst di
      exact hc k b.dims[k] (List.getElem?_eq_getElem hkB)
    · have hDimK : b.dim k = DimVal.broadcast := by
        simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hkB)]
      rw [hDimK] at hRawI; subst di
      exact Or.inl rfl

theorem injectiveStorage_transpose {b : BufferVal} {allocDims : List DimVal} {r : Nat}
    {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hCM : CoordMapInRange b)
    (hBij : isBijectivePerm r perm = true) (hInj : InjectiveStorage b allocDims) :
    InjectiveStorage (b.transpose perm) allocDims := by
  obtain ⟨_, _, hTRank, _, _⟩ := transpose_nonBroadcast_props hNb hRank hBij
  obtain ⟨_, _, hEach⟩ := isBijectivePerm_props hBij
  intro c₁ c₂ hc₁ hc₂ hFold d hd
  rw [hTRank] at hd
  obtain ⟨k, hk, hpd⟩ := hEach d hd
  have hc₁' := (transpose_containsCoord_iff (le_of_eq hRank) hBij c₁).mp hc₁
  have hc₂' := (transpose_containsCoord_iff (le_of_eq hRank) hBij c₂).mp hc₂
  rw [transpose_toAllocCoord_of_nonBroadcast hNb hRank hCM hBij c₁,
      transpose_toAllocCoord_of_nonBroadcast hNb hRank hCM hBij c₂] at hFold
  have hEq := hInj _ _ hc₁' hc₂' hFold k (hRank.symm ▸ hk)
  rw [transposeInvCoord_getD_of_perm hBij hd hk hpd c₁,
      transposeInvCoord_getD_of_perm hBij hd hk hpd c₂] at hEq
  exact hEq

/-- For a possibly-broadcast buffer `b` whose `coordMap = CoordMap.identity b.dims.length`
    (such as an external input or constant buffer) and storage dims `storageDims = b.dims`,
    `transpose` preserves `foldCoord storageDims` on every coordinate even when
    `dropTrailingBroadcasts` drops broadcast dimensions! -/
theorem transpose_foldCoord_of_identity {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hRank : b.rank ≤ r) (hId : b.coordMap = CoordMap.identity b.dims.length)
    (hBij : isBijectivePerm r perm = true) (c : Coord) :
    foldCoord b.dims ((b.transpose perm).toAllocCoord c) =
      foldCoord b.dims (b.toAllocCoord (transposeInvCoord r perm c)) := by
  obtain ⟨hLen, hUniq, _⟩ := isBijectivePerm_props hBij
  set rawDims := perm.map fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast
  set finalDims := dropTrailingBroadcasts rawDims
  set effPerm := perm.take finalDims.length
  obtain ⟨hFLen, _, hFDrop⟩ := dropTrailingBroadcasts_prefix_props rawDims
  have hFLen' : finalDims.length ≤ rawDims.length := hFLen
  have hRawLen : rawDims.length = r := by simp [rawDims, hLen]
  apply List.ext_getElem?
  intro k
  simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx]
  by_cases hk : k < b.dims.length
  · rw [List.getElem?_eq_getElem hk]
    simp only [Nat.zero_add, Option.map_some, Option.some.injEq]
    by_cases hStr0 : b.dims[k].stride = 0
    · simp [DimVal.slotCoord, hStr0]
    · congr 1
      have hkR : k < r := Nat.lt_of_lt_of_le hk hRank
      obtain ⟨i, ⟨hi, hpi⟩, hiU⟩ := hUniq k hkR
      have hiF : i < finalDims.length := by
        by_contra hGe
        obtain ⟨d', hd', hs0⟩ := hFDrop i (Nat.le_of_not_lt hGe) (by omega)
        have hRawI : rawDims[i]? = some b.dims[k] := by
          simp only [rawDims, List.getElem?_map, hpi, Option.map_some]
          simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]
        rw [hRawI, Option.some.injEq] at hd'; subst d'; exact hStr0 hs0
      -- Show `effPerm` matches `k` uniquely at `i`.
      have hEffLen : effPerm.length = finalDims.length := by
        simp [effPerm, List.length_take]; omega
      have hEffI : effPerm[i]? = some (some k) := by
        simp only [effPerm, List.getElem?_take, hiF, ↓reduceIte]; exact hpi
      have hMatch : ((effPerm.zipIdx).filterMap fun (p, newIdx) =>
          if p == some k then some (newIdx, (1 : Int)) else none) = [(i, 1)] := by
        set xs := (effPerm.zipIdx).filterMap fun (p, newIdx) =>
          if p == some k then some (newIdx, (1 : Int)) else none
        have hMem : ∀ q ∈ xs, q = (i, 1) := by
          intro q hq; rw [List.mem_filterMap] at hq
          rcases hq with ⟨⟨p?, idx⟩, hmem, hEq⟩
          by_cases hBeq : (p? == some k) = true
          · simp only [hBeq, ↓reduceIte, Option.some.injEq] at hEq; subst q
            have hP : p? = some k := beq_iff_eq.mp hBeq; subst p?
            obtain ⟨j, hj, hGj⟩ := List.getElem_of_mem hmem
            have hjL : j < effPerm.length := by simpa using hj
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hGj
            have hIdxEq : idx = j := by omega
            subst idx
            have hjP : perm[j]? = some (some k) := by
              have hE : effPerm[j]? = some (some k) := by rw [List.getElem?_eq_getElem hjL, hGj.1]
              simpa [effPerm, List.getElem?_take, show j < finalDims.length by omega] using hE
            have hEqI : j = i := hiU j ⟨by omega, hjP⟩
            subst hEqI; rfl
          · simp only [hBeq, Bool.false_eq_true, ↓reduceIte] at hEq; cases hEq
        have hIn : (i, (1 : Int)) ∈ xs := by
          rw [List.mem_filterMap]
          refine ⟨(some k, i), ?_, by simp⟩
          have hiL : i < (effPerm.zipIdx).length := by simp [hEffLen, hiF]
          have hG : (effPerm.zipIdx)[i] = (some k, i) := by
            rw [List.getElem_zipIdx]
            exact Prod.ext (Option.some.inj ((List.getElem?_eq_getElem (by omega)).symm.trans hEffI)) (by omega)
          rw [← hG]; exact List.getElem_mem hiL
        have hNd : xs.Nodup := by
          have hZNd : (effPerm.zipIdx).Nodup := zipIdx_nodup effPerm 0
          have hFmNd : ∀ (l : List (Option Nat × Nat)), l.Nodup →
              (l.filterMap fun (p, newIdx) => if p == some k then some (newIdx, (1 : Int)) else none).Nodup := by
            intro l; induction l with
            | nil => intro _; simp
            | cons x lr ih =>
              intro hnd; obtain ⟨hxNot, hndR⟩ := List.nodup_cons.mp hnd
              rcases x with ⟨p?, idx⟩; simp only [List.filterMap_cons]
              by_cases hEq : (p? == some k) = true
              · simp only [hEq, ↓reduceIte]
                have hp := beq_iff_eq.mp hEq; subst p?
                refine List.nodup_cons.mpr ⟨fun hmem => ?_, ih hndR⟩
                rw [List.mem_filterMap] at hmem; rcases hmem with ⟨⟨p2, idx2⟩, hm2, heq2⟩
                by_cases h2 : (p2 == some k) = true
                · simp only [h2, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at heq2
                  have hp2 := beq_iff_eq.mp h2; subst p2
                  rcases heq2 with ⟨rfl, _⟩; exact hxNot hm2
                · simp only [h2, Bool.false_eq_true, ↓reduceIte] at heq2; cases heq2
              · simp only [hEq, Bool.false_eq_true, ↓reduceIte]; exact ih hndR
          exact hFmNd _ hZNd
        cases hxs : xs with
        | nil => rw [hxs] at hIn; simp at hIn
        | cons a rest =>
          have ha : a = (i, 1) := hMem a (by rw [hxs]; exact List.mem_cons_self)
          subst ha
          cases rest with
          | nil => rfl
          | cons b rest' =>
            rw [hxs] at hNd
            have hb : b = (i, 1) := hMem b (by rw [hxs]; exact List.mem_cons_of_mem _ List.mem_cons_self)
            subst hb; exact absurd List.mem_cons_self (List.nodup_cons.mp hNd).1
      -- Evaluate both sides at axis `k`.
      have hRhs : (b.toAllocCoord (transposeInvCoord r perm c)).getD k 0 = c.getD i 0 := by
        simp only [BufferVal.toAllocCoord, hId, CoordMap.eval, CoordMap.identity,
          List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hk,
          Option.map_some, Option.getD_some, AxisExpr.eval_var]
        exact transposeInvCoord_getD_of_perm hBij hi hkR hpi c
      have hLhs : ((b.transpose perm).toAllocCoord c).getD k 0 = c.getD i 0 := by
        simp only [BufferVal.toAllocCoord, BufferVal.transpose, hId, CoordMap.eval,
          CoordMap.composeTranspose, CoordMap.identity, List.getD_eq_getElem?_getD,
          List.getElem?_map, List.getElem?_range hk, Option.map_some, Option.getD_some]
        change ((AxisExpr.var k).composeTranspose effPerm _).eval c = c.getD i 0
        unfold AxisExpr.var AxisExpr.composeTranspose
        simp only [List.foldl_cons, List.foldl_nil, hMatch, List.isEmpty_cons,
          Bool.false_eq_true, ↓reduceIte, List.nil_append, AxisExpr.eval]
        omega
      rw [hLhs, hRhs]
  · rw [List.getElem?_eq_none (Nat.le_of_not_lt hk)]; rfl

theorem transpose_readBuf_eq_of_identity (h : Heap) {b : BufferVal} {r : Nat}
    {perm : List (Option Nat)}
    (hRank : b.rank ≤ r) (hId : b.coordMap = CoordMap.identity b.dims.length)
    (hBij : isBijectivePerm r perm = true)
    (hStorageDims : (∀ cb, b.backing = .const cb → cb.dims = b.dims) ∧
      (∀ id a, b.backing = .alloc id → h.get? id = some a → a.dims = b.dims))
    (c : Coord) :
    h.readBuf (b.transpose perm) c = h.readBuf b (transposeInvCoord r perm c) := by
  unfold Heap.readBuf
  have hContIff : (b.transpose perm).containsCoord c = b.containsCoord (transposeInvCoord r perm c) := by
    apply Bool.eq_iff_iff.mpr
    rw [containsCoord_iff, containsCoord_iff]
    exact transpose_containsCoord_iff hRank hBij c
  rw [hContIff]
  by_cases hC : b.containsCoord (transposeInvCoord r perm c) = true
  · simp only [hC, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    change (match b.backing with
      | .none => none
      | .const cb => cb.read ((b.transpose perm).toAllocCoord c)
      | .alloc id =>
        match h.get? id with
        | some a => if a.alive then a.read ((b.transpose perm).toAllocCoord c) else none
        | none => none) = _
    cases hbk : b.backing with
    | none => rfl
    | const cb =>
      dsimp only
      unfold ConstBuffer.read
      rw [hStorageDims.1 cb hbk, transpose_foldCoord_of_identity hRank hId hBij c]
    | alloc id =>
      dsimp only
      cases hG : h.get? id with
      | none => rfl
      | some a =>
        dsimp only
        split
        · unfold Alloc.read
          rw [hStorageDims.2 id a hbk hG, transpose_foldCoord_of_identity hRank hId hBij c]
        · rfl
  · simp [hC]

/-- Diagonal coordinate-map invariant for Stage 3b `.shiftedMakeBuffer` chains:
    each axis `d < b.rank` is either `AxisExpr.var d` (when folded) or `⟨offs[d], [(d, 1)]⟩`. -/
def DiagonalCoordMap (b : BufferVal) (offs : List Int) : Prop :=
  b.coordMap.length = b.rank ∧ offs.length = b.rank ∧
  ∀ d < b.rank,
    b.coordMap[d]? = some (if (b.dim d).foldFactor > 0 then AxisExpr.var d else ⟨offs.getD d 0, [(d, 1)]⟩)

theorem diagonalCoordMap_identity (b : BufferVal) (hId : b.coordMap = CoordMap.identity b.rank) :
    DiagonalCoordMap b (List.replicate b.rank 0) := by
  refine ⟨by rw [hId]; simp [CoordMap.identity], by simp, fun d hd => ?_⟩
  rw [hId]; simp only [CoordMap.identity, List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.some.injEq]
  split
  · rfl
  · simp [AxisExpr.var, List.getD_eq_getElem?_getD, hd]

theorem diagonalCoordMap_cropDim {b : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) (d : Nat) (lo hi : Int) :
    DiagonalCoordMap (b.cropDim d lo hi) offs := by
  refine ⟨by rw [BufferVal.cropDim_coordMap, BufferVal.cropDim_rank]; exact hDiag.1,
    by rw [BufferVal.cropDim_rank]; exact hDiag.2.1, fun i hi' => ?_⟩
  rw [BufferVal.cropDim_rank] at hi'
  have hFlEq : ((b.cropDim d lo hi).dim i).foldFactor = (b.dim i).foldFactor := by
    have hMap := (cropDim_dim_props b d lo hi i).2.1
    unfold BufferVal.dim
    simp only [List.getD_eq_getElem?_getD]
    cases h1 : (b.cropDim d lo hi).dims[i]? <;> cases h2 : b.dims[i]? <;> simp_all
  rw [BufferVal.cropDim_coordMap, hFlEq]
  exact hDiag.2.2 i hi'

theorem diagonalCoordMap_cropBuffer {b : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) (bounds : List (Option Int × Option Int)) :
    DiagonalCoordMap (b.cropBuffer bounds) offs := by
  refine ⟨by rw [cropBuffer_coordMap, cropBuffer_rank]; exact hDiag.1,
    by rw [cropBuffer_rank]; exact hDiag.2.1, fun i hi => ?_⟩
  rw [cropBuffer_rank] at hi
  have hFlEq : ((b.cropBuffer bounds).dim i).foldFactor = (b.dim i).foldFactor := by
    have hMap := (cropBuffer_dim_props b bounds i).2.1
    unfold BufferVal.dim
    simp only [List.getD_eq_getElem?_getD]
    cases h1 : (b.cropBuffer bounds).dims[i]? <;> cases h2 : b.dims[i]? <;> simp_all
  rw [cropBuffer_coordMap, hFlEq]
  exact hDiag.2.2 i hi

theorem diagonalCoordMap_coordMapInRange {b : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) : CoordMapInRange b := by
  intro ae hae p hp
  obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hae
  have hdR : d < b.rank := hDiag.1 ▸ hd
  have hGet := hDiag.2.2 d hdR
  rw [List.getElem?_eq_getElem hd, Option.some.injEq] at hGet
  rw [hGet] at hp
  split at hp <;> simp only [AxisExpr.var, List.mem_singleton] at hp <;> subst p <;> exact hdR

/-- Unconditional properties of `buildMakeBufferVal` emitted for `.shiftedMakeBuffer`
    (valid whether `rawDims` is empty or non-empty). -/
theorem shiftedMakeBuffer_any_props {parent : BufferVal} {atVals : List (Option Int)}
    {esV : Int} {rawDims : List DimVal}
    (hEs : esV ≥ 0)
    (hRawNb : ∀ d ∈ rawDims, d.stride ≠ 0)
    (hRawOk : ∀ d ∈ rawDims, d.allocExtent ≥ 0) :
    ∃ child : BufferVal,
      buildMakeBufferVal (some (.ptr (parent.bufferAt atVals))) esV rawDims = .ok child ∧
      child.validate = true ∧
      child.elemSize = esV ∧
      child.dims = rawDims ∧
      NonBroadcast child ∧
      CoordMapInRange child ∧
      (child.backing = parent.backing ∨ child.backing = .none) := by
  have hDrop : dropTrailingBroadcasts rawDims = rawDims :=
    dropTrailingBroadcasts_of_all_nonzero hRawNb
  have hVal : ∀ (bk : BufBacking) (cm : CoordMap),
      ({ backing := bk, elemSize := esV, dims := rawDims, coordMap := cm } : BufferVal).validate = true := by
    intro bk cm
    unfold BufferVal.validate
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
    exact ⟨hEs, fun d hd => hRawOk d hd⟩
  cases hAt : parent.bufferAt atVals with
  | none =>
    refine ⟨⟨.none, esV, rawDims, CoordMap.identity rawDims.length⟩, by simp [buildMakeBufferVal, hDrop],
      hVal _ _, rfl, rfl, hRawNb, ?_, Or.inr rfl⟩
    intro ae hae p hp
    simp only [CoordMap.identity, List.mem_map, List.mem_range] at hae
    rcases hae with ⟨d, hd, rfl⟩
    simp only [AxisExpr.var, List.mem_singleton] at hp; subst p; exact hd
  | some ptr =>
    have hPtrBk : ptr.backing = parent.backing := by
      unfold BufferVal.bufferAt at hAt
      split at hAt; · cases hAt
      · dsimp only at hAt; split at hAt; · cases hAt
        · simp only [Option.some.injEq] at hAt; rw [← hAt]
    set child : BufferVal :=
      { backing := ptr.backing
        elemSize := esV
        dims := rawDims
        coordMap := (ptr.coord.zipIdx).map fun (offset, d) =>
          if d < rawDims.length then
            let dd := rawDims.getD d DimVal.broadcast
            if dd.stride == 0 then AxisExpr.const offset
            else if dd.foldFactor > 0 then AxisExpr.var d
            else ⟨offset - dd.min, [(d, 1)]⟩
          else AxisExpr.const offset }
    refine ⟨child, by simp [buildMakeBufferVal, hDrop, child], hVal _ _, rfl, rfl, hRawNb, ?_, Or.inl hPtrBk⟩
    intro ae hae p hp
    simp only [child, List.mem_map] at hae
    rcases hae with ⟨⟨off, d⟩, _, rfl⟩
    dsimp only at hp
    split at hp
    · rename_i hd
      split at hp
      · simp [AxisExpr.const] at hp
      · split at hp
        · simp only [AxisExpr.var, List.mem_singleton] at hp; subst p; exact hd
        · simp only [List.mem_singleton] at hp; subst p; exact hd
    · simp [AxisExpr.const] at hp

/-- Exact properties of `buildMakeBufferVal` emitted for `.shiftedMakeBuffer` when the child box
    is non-empty and `parent` is a live `NonBroadcast` buffer with `DiagonalCoordMap parent pOffs`:
    `parent.bufferAt atVals` returns `some ptr`, `child` inherits `parent.backing`, preserves
    `DiagonalCoordMap` with summed offsets `pOffs + offVals`, and satisfies
    `child.toAllocCoord c = parent.toAllocCoord (c + offVals)` on every coordinate `c`! -/
theorem shiftedMakeBuffer_nonempty_props {parent : BufferVal} {pOffs offVals : List Int}
    {inh : List Bool} {atVals : List (Option Int)} {esV : Int} {rawDims : List DimVal}
    {r : Nat}
    (hRankP : parent.rank = r)
    (hBkP : parent.backing.isNone = false)
    (hDiagP : DiagonalCoordMap parent pOffs)
    (hEs : esV ≥ 0)
    (hRawLen : rawDims.length = r)
    (hOffLen : offVals.length = r)
    (hAtLen : atVals.length = r)
    (hRawProps : ∀ d < r, ∀ dv, rawDims[d]? = some dv →
      dv.stride = 1 ∧ dv.allocExtent ≥ 0 ∧
      (inh.getD d false = true →
        dv.foldFactor > 0 ∧ (parent.dim d).foldFactor > 0 ∧ offVals.getD d 0 = 0 ∧ atVals[d]? = some none) ∧
      (inh.getD d false = false →
        dv.foldFactor ≤ 0 ∧ (parent.dim d).foldFactor ≤ 0 ∧
        atVals[d]? = some (some (dv.min + offVals.getD d 0)) ∧
        (parent.dim d).Contains (dv.min + offVals.getD d 0))) :
    ∃ child : BufferVal,
      buildMakeBufferVal (some (.ptr (parent.bufferAt atVals))) esV rawDims = .ok child ∧
      child.validate = true ∧
      child.backing = parent.backing ∧
      child.elemSize = esV ∧
      child.dims = rawDims ∧
      NonBroadcast child ∧
      DiagonalCoordMap child (List.zipWith (· + ·) pOffs offVals) ∧
      (∀ c : Coord,
        child.toAllocCoord c =
          parent.toAllocCoord ((List.range r).map fun d => c.getD d 0 + offVals.getD d 0)) := by
  have hRawNb : ∀ d ∈ rawDims, d.stride ≠ 0 := by
    intro d hd; obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
    have h1 := (hRawProps i (hRawLen ▸ hi) rawDims[i] (List.getElem?_eq_getElem hi)).1
    omega
  have hDrop : dropTrailingBroadcasts rawDims = rawDims :=
    dropTrailingBroadcasts_of_all_nonzero hRawNb
  have hInBounds : ((atVals.zipIdx).all fun (at?, i) =>
      match at? with | some v => (parent.dim i).contains v | none => true) = true := by
    rw [List.all_eq_true]; intro p hp
    obtain ⟨i, hi, hGi⟩ := List.getElem_of_mem hp
    have hiL : i < atVals.length := by simpa using hi
    have hiR : i < r := hAtLen ▸ hiL
    rw [List.getElem_zipIdx] at hGi; rcases p with ⟨at?, idx⟩
    simp only [Prod.mk.injEq, Nat.zero_add] at hGi; rcases hGi with ⟨hAtI, hIdx⟩; subst hIdx
    have hiRaw : i < rawDims.length := hRawLen.symm ▸ hiR
    have hP := hRawProps i hiR rawDims[i] (List.getElem?_eq_getElem hiRaw)
    have hAtEq : atVals[i]? = some at? := by rw [List.getElem?_eq_getElem hiL, hAtI]
    dsimp only
    cases hInh : inh.getD i false with
    | true =>
      have hN := (hP.2.2.1 hInh).2.2.2
      rw [hAtEq, Option.some.injEq] at hN; rw [hN]
    | false =>
      obtain ⟨_, _, hS, hCont⟩ := hP.2.2.2 hInh
      rw [hAtEq, Option.some.injEq] at hS; rw [hS]
      unfold DimVal.contains
      rcases hCont with hBr | ⟨hLo, hHi⟩
      · simp [hBr]
      · simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
        exact Or.inr ⟨hLo, hHi⟩
  set fullCoord : Coord := (List.range parent.rank).map fun i =>
    match atVals.getD i none with
    | some v => v
    | none => let di := parent.dim i; if di.stride == 0 || di.foldFactor > 0 then 0 else di.min
  have hAtSome : parent.bufferAt atVals = some ⟨parent.backing, parent.toAllocCoord fullCoord⟩ := by
    unfold BufferVal.bufferAt
    simp only [hBkP, Bool.false_eq_true, ↓reduceIte]
    split
    · rename_i hBad
      exfalso
      simp only [Bool.not_eq_true'] at hBad
      have ⟨p, hpMem, hpFalse⟩ := List.all_eq_false.mp hBad
      have hpTrue := List.all_eq_true.mp hInBounds p hpMem
      rcases p with ⟨at?, i⟩
      cases at? <;> simp_all
    · rfl
  set ptr : BufPtr := ⟨parent.backing, parent.toAllocCoord fullCoord⟩
  have hPtrCoordLen : ptr.coord.length = r := by
    simp [ptr, BufferVal.toAllocCoord, CoordMap.eval, hDiagP.1, hRankP]
  have hPtrCoordGet : ∀ (d : Nat) (hd : d < r), ptr.coord[d]? =
      some (if inh.getD d false then 0 else pOffs.getD d 0 + (rawDims[d]'(hRawLen.symm ▸ hd)).min + offVals.getD d 0) := by
    intro d hd
    have hdP : d < parent.rank := hRankP.symm ▸ hd
    have hRawD : d < rawDims.length := hRawLen.symm ▸ hd
    have hP := hRawProps d hd rawDims[d] (List.getElem?_eq_getElem hRawD)
    have hCMd := hDiagP.2.2 d hdP
    simp only [ptr, BufferVal.toAllocCoord, CoordMap.eval, List.getElem?_map, hCMd, Option.map_some, Option.some.injEq]
    cases hInh : inh.getD d false with
    | true =>
      obtain ⟨_, hFlP, _, hAtN⟩ := hP.2.2.1 hInh
      simp only [hFlP, ↓reduceIte, AxisExpr.eval_var]
      simp only [fullCoord, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hdP,
        Option.map_some, Option.getD_some, hAtN, hFlP, decide_true, Bool.or_true, ↓reduceIte]
    | false =>
      obtain ⟨_, hFlP, hAtS, _⟩ := hP.2.2.2 hInh
      have hNotGt : ¬ ((parent.dim d).foldFactor > 0) := by omega
      simp only [hNotGt, Bool.false_eq_true, ↓reduceIte, AxisExpr.eval, List.foldl_cons, List.foldl_nil]
      have hFullD : fullCoord.getD d 0 = rawDims[d].min + offVals.getD d 0 := by
        simp [fullCoord, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hdP, hAtS]
      rw [hFullD]; omega
  set child : BufferVal :=
    { backing := parent.backing
      elemSize := esV
      dims := rawDims
      coordMap := (ptr.coord.zipIdx).map fun (offset, d) =>
        if d < rawDims.length then
          let dd := rawDims.getD d DimVal.broadcast
          if dd.stride == 0 then AxisExpr.const offset
          else if dd.foldFactor > 0 then AxisExpr.var d
          else ⟨offset - dd.min, [(d, 1)]⟩
        else AxisExpr.const offset }
  have hBuild : buildMakeBufferVal (some (.ptr (parent.bufferAt atVals))) esV rawDims = .ok child := by
    rw [hAtSome]; simp [buildMakeBufferVal, hDrop, child, ptr]
  have hVal : child.validate = true := by
    unfold BufferVal.validate; simp only [child, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
    exact ⟨hEs, fun d hd => by
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
      exact (hRawProps i (hRawLen ▸ hi) rawDims[i] (List.getElem?_eq_getElem hi)).2.1⟩
  have hDiagC : DiagonalCoordMap child (List.zipWith (· + ·) pOffs offVals) := by
    have hPOffLen : pOffs.length = r := hRankP ▸ hDiagP.2.1
    refine ⟨by simp [child, BufferVal.rank, hPtrCoordLen, hRawLen],
      by simp [BufferVal.rank, child, hPOffLen, hOffLen, hRawLen], fun d hd => ?_⟩
    have hdR : d < r := by simpa [child, BufferVal.rank, hRawLen] using hd
    have hRawD : d < rawDims.length := hRawLen.symm ▸ hdR
    have hP := hRawProps d hdR rawDims[d] (List.getElem?_eq_getElem hRawD)
    have hDimC : child.dim d = rawDims[d] := by
      simp [child, BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hRawD]
    have hZipD : (ptr.coord.zipIdx)[d]? =
        some (if inh.getD d false then 0 else pOffs.getD d 0 + rawDims[d].min + offVals.getD d 0, d) := by
      rw [List.getElem?_zipIdx, hPtrCoordGet d hdR]; simp
    simp only [child, List.getElem?_map, hZipD, Option.map_some, Option.some.injEq, hRawD, ↓reduceIte]
    have hGetD : rawDims.getD d DimVal.broadcast = rawDims[d] := by
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hRawD]
    rw [hGetD, hDimC, hP.1]
    simp only [show ((1 : Int) == 0) = false by decide, Bool.false_eq_true, ↓reduceIte]
    cases hInh : inh.getD d false with
    | true =>
      obtain ⟨hFlC, _, _, _⟩ := hP.2.2.1 hInh
      simp [hFlC]
    | false =>
      obtain ⟨hFlC, _, _, _⟩ := hP.2.2.2 hInh
      have hNotGt : ¬ (rawDims[d].foldFactor > 0) := by omega
      simp only [Bool.false_eq_true, ↓reduceIte, hNotGt]
      have hSum : (List.zipWith (· + ·) pOffs offVals).getD d 0 = pOffs.getD d 0 + offVals.getD d 0 := by
        simp [List.getD_eq_getElem?_getD, List.getElem?_zipWith,
          List.getElem?_eq_getElem (show d < pOffs.length by omega),
          List.getElem?_eq_getElem (show d < offVals.length by omega)]
      rw [hSum]; congr 1; omega
  have hToAlloc : ∀ c : Coord,
      child.toAllocCoord c =
        parent.toAllocCoord ((List.range r).map fun d => c.getD d 0 + offVals.getD d 0) := by
    intro c
    apply List.ext_getElem?
    intro d
    simp only [BufferVal.toAllocCoord, CoordMap.eval, List.getElem?_map]
    by_cases hd : d < r
    · have hdC : d < child.rank := by simp [child, BufferVal.rank, hRawLen, hd]
      have hdP : d < parent.rank := hRankP.symm ▸ hd
      have hRawD : d < rawDims.length := hRawLen.symm ▸ hd
      have hP := hRawProps d hd rawDims[d] (List.getElem?_eq_getElem hRawD)
      have hDimC : child.dim d = rawDims[d] := by
        simp [child, BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hRawD]
      rw [hDiagC.2.2 d hdC, hDiagP.2.2 d hdP, hDimC]
      simp only [Option.map_some, Option.some.injEq]
      cases hInh : inh.getD d false with
      | true =>
        obtain ⟨hFlC, hFlP, hOff0, _⟩ := hP.2.2.1 hInh
        simp only [hFlC, hFlP, ↓reduceIte, AxisExpr.eval_var]
        simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hd,
          Option.map_some, Option.getD_some]
        rw [List.getD_eq_getElem?_getD] at hOff0
        rw [hOff0]; omega
      | false =>
        obtain ⟨hFlC, hFlP, _, _⟩ := hP.2.2.2 hInh
        have hNG1 : ¬ (rawDims[d].foldFactor > 0) := by omega
        have hNG2 : ¬ ((parent.dim d).foldFactor > 0) := by omega
        have hPOffLen : pOffs.length = r := hRankP ▸ hDiagP.2.1
        have hSum : (List.zipWith (· + ·) pOffs offVals).getD d 0 = pOffs.getD d 0 + offVals.getD d 0 := by
          simp [List.getD_eq_getElem?_getD, List.getElem?_zipWith,
            List.getElem?_eq_getElem (show d < pOffs.length by omega),
            List.getElem?_eq_getElem (show d < offVals.length by omega)]
        simp only [hNG1, hNG2, ↓reduceIte, AxisExpr.eval, List.foldl_cons, List.foldl_nil, hSum,
          List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.getD_some]
        omega
    · have hGeC : child.coordMap.length ≤ d := by rw [hDiagC.1, show child.rank = r by simp [child, BufferVal.rank, hRawLen]]; omega
      have hGeP : parent.coordMap.length ≤ d := by rw [hDiagP.1, hRankP]; omega
      rw [List.getElem?_eq_none hGeC, List.getElem?_eq_none hGeP]
      rfl
  exact ⟨child, hBuild, hVal, rfl, rfl, rfl, hRawNb, hDiagC, hToAlloc⟩

theorem evalEdgeMap_sliceView_getD_eq_insertSlicedCoords {tr : AliasTransform}
    {slices : List (Option Expr)} (hEk : tr.emitKind = .sliceView slices)
    (parentRank : Nat) (offVals : List Int) (sliceVals : List (Option Int)) (c : Coord) :
    ∀ d < parentRank,
      (evalEdgeMap tr parentRank offVals sliceVals c).getD d 0 =
        (insertSlicedCoords sliceVals c).getD d 0 := by
  unfold evalEdgeMap; rw [hEk]; dsimp only
  suffices ∀ (n : Nat) (svs : List (Option Int)) (ci d : Nat), d < n →
      (evalEdgeMap.ins c n svs ci).getD d 0 =
        (match svs with
         | [] => c.getD (ci + d) 0
         | _ => (insertSlicedCoords svs (c.drop ci)).getD d 0) by
    intro d hd
    have h := this parentRank sliceVals 0 d hd
    cases sliceVals with
    | nil => simpa [insertSlicedCoords] using h
    | cons _ _ => simpa using h
  intro n; induction n with
  | zero => intro _ _ _ hd; omega
  | succ n' ih =>
    intro svs ci d hd
    cases svs with
    | nil =>
      cases d with
      | zero => simp [evalEdgeMap.ins]
      | succ d' =>
        simp only [evalEdgeMap.ins, List.getD_eq_getElem?_getD, List.getElem?_cons_succ]
        have h := ih [] (ci + 1) d' (by omega)
        simpa [List.getD_eq_getElem?_getD, show ci + 1 + d' = ci + (d' + 1) by omega] using h
    | cons s? sRest =>
      cases s? with
      | some v =>
        cases d with
        | zero => simp [evalEdgeMap.ins, insertSlicedCoords]
        | succ d' =>
          have h := ih sRest ci d' (by omega)
          cases sRest with
          | nil =>
            simpa [evalEdgeMap.ins, insertSlicedCoords, List.getD_eq_getElem?_getD, List.getElem?_drop] using h
          | cons _ _ =>
            simpa [evalEdgeMap.ins, insertSlicedCoords, List.getD_eq_getElem?_getD] using h
      | none =>
        have hHeadDrop : ∀ (l : List Int) (k : Nat),
            (match l.drop k with | [] => 0 | v :: _ => v) = l.getD k 0 := by
          intro l k; induction l generalizing k with
          | nil => simp
          | cons x xr ihL => cases k with | zero => simp | succ k' => exact ihL k'
        have hTailDrop : ∀ (l : List Int) (k : Nat), (l.drop k).tail = l.drop (k + 1) := by
          intro l k; induction l generalizing k with
          | nil => simp
          | cons x xr ihL => cases k with | zero => simp | succ k' => exact ihL k'
        cases d with
        | zero =>
          simp only [evalEdgeMap.ins, List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some]
          cases hDC : c.drop ci with
          | nil =>
            have h0 := hHeadDrop c ci; rw [hDC] at h0
            simpa [insertSlicedCoords, List.getD_eq_getElem?_getD] using h0.symm
          | cons v cr =>
            have h0 := hHeadDrop c ci; rw [hDC] at h0
            simpa [insertSlicedCoords, List.getD_eq_getElem?_getD] using h0.symm
        | succ d' =>
          have h := ih sRest (ci + 1) d' (by omega)
          have hStep : (insertSlicedCoords (none :: sRest) (c.drop ci)).getD (d' + 1) 0 =
              (insertSlicedCoords sRest (c.drop (ci + 1))).getD d' 0 := by
            cases hDC : c.drop ci with
            | nil =>
              have hT := hTailDrop c ci; rw [hDC] at hT
              simp [insertSlicedCoords, ← hT]
            | cons v cr =>
              have hT := hTailDrop c ci; rw [hDC] at hT
              simp [insertSlicedCoords, ← hT]
          rw [show (evalEdgeMap.ins c (n' + 1) (none :: sRest) ci).getD (d' + 1) 0 =
              (evalEdgeMap.ins c n' sRest (ci + 1)).getD d' 0 by rfl, hStep]
          cases sRest with
          | nil =>
            simpa [insertSlicedCoords, List.getD_eq_getElem?_getD, List.getElem?_drop,
              show ci + 1 + d' = ci + (d' + 1) by omega] using h
          | cons _ _ => exact h

end Slinky.Builder
