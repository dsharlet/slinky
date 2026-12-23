/-
Structural BufferVal predicates, CoordMapInRange, ContainsCoord, cropBuffer, and sliceBuffer lemmas.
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
public import Slinky.Builder.Tactics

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

@[slinky_arith, grind =]
theorem canonCoord_length (n : Nat) (c : Coord) : (canonCoord n c).length = n := by
  simp only [canonCoord, List.length_map, List.length_range]

@[slinky_arith, grind =]
theorem canonCoord_getD {n d : Nat} (hd : d < n) (c : Coord) : (canonCoord n c).getD d 0 = c.getD d 0 := by
  simp only [canonCoord, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.getD_some]

@[slinky_arith]
theorem canonCoord_of_length {n : Nat} {c : Coord} (hl : c.length = n) : canonCoord n c = c :=
  List.ext_getElem (by simp only [canonCoord, List.length_map, List.length_range, hl]) fun _ _ h2 => by
    simp only [canonCoord, List.getElem_map, List.getElem_range, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2, Option.getD_some]

/-! ### Private Helpers -/

private theorem mem_zipIdx_iff {α : Type _} {xs : List α} {x : α} {i : Nat} :
    (x, i) ∈ xs.zipIdx ↔ xs[i]? = some x := by
  refine ⟨fun h => ?_, fun h => ?_⟩
  · obtain ⟨k, hk, hget⟩ := List.getElem_of_mem h
    simp only [List.length_zipIdx] at hk; rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
    rcases hget with ⟨rfl, rfl⟩; simp only [Nat.zero_add, List.getElem?_eq_getElem hk]
  · obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp h
    exact List.mem_iff_getElem.mpr ⟨i, by simp only [List.length_zipIdx, hi], by simp only [List.getElem_zipIdx, Nat.zero_add]⟩

private theorem dims_all_contains_iff (dims : List DimVal) (c : Coord) :
    ((dims.zipIdx).all fun (d, i) => d.contains (c.getD i 0)) = true ↔
      ∀ (i : Nat) (d : DimVal), dims[i]? = some d → d.Contains (c.getD i 0) := by
  simp only [List.all_eq_true, Prod.forall, mem_zipIdx_iff, DimVal.contains_iff]
  exact ⟨fun h i d hd => h d i hd, fun h d i hd => h i d hd⟩

private theorem foldl_terms_add (ts : List (Nat × Int)) (c : Coord) (a b : Int) :
    ts.foldl (fun acc (j, s) => acc + s * c.getD j 0) (a + b) =
    a + ts.foldl (fun acc (j, s) => acc + s * c.getD j 0) b := by
  induction ts generalizing b with | nil => rfl | cons _ _ ih => simp only [List.foldl_cons, Int.add_assoc]; exact ih _

private theorem buf_dim_eq_getElem {b : BufferVal} {d : Nat} (hd : d < b.dims.length) : b.dim d = b.dims[d] := by
  simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd, Option.getD_some]

private theorem coord_tail_getD (c : Coord) (k : Nat) : c.tail.getD k 0 = c.getD (k + 1) 0 := by cases c <;> rfl

private theorem list_snoc_rec {α : Type _} {motive : List α → Prop} (hnil : motive [])
    (hsnoc : ∀ xs x, motive xs → motive (xs ++ [x])) (l : List α) : motive l := by
  rw [← List.reverse_reverse l]; induction l.reverse with
  | nil => exact hnil
  | cons x _ ih => rw [List.reverse_cons]; exact hsnoc _ x ih

/-! ### `ContainsCoord` & Domain Equivalence -/

theorem containsCoord_iff (b : BufferVal) (c : Coord) : b.containsCoord c = true ↔ b.ContainsCoord c :=
  dims_all_contains_iff b.dims c

theorem mathBuf_containsCoord_iff (m : MathBuf) (c : Coord) : m.containsCoord c = true ↔ m.ContainsCoord c :=
  dims_all_contains_iff m.dims c

private theorem readBuf_eq_of_view (h : Heap) {b₁ b₂ : BufferVal} {c : Coord}
    (h1 : b₁.ContainsCoord c) (h2 : b₂.ContainsCoord c)
    (hcm : b₁.coordMap = b₂.coordMap) (hb : b₁.backing = b₂.backing) : h.readBuf b₁ c = h.readBuf b₂ c := by
  simp only [Heap.readBuf, (containsCoord_iff _ _).mpr h1, (containsCoord_iff _ _).mpr h2,
    Bool.not_true, Bool.false_eq_true, ↓reduceIte, BufferVal.toAllocCoord, hcm, hb]

theorem containsCoord_iff_domain {b : BufferVal} (hNb : NonBroadcast b) (c : Coord) :
    b.ContainsCoord c ↔ Box.ContainsCoord b.domain c := by
  unfold BufferVal.ContainsCoord Box.ContainsCoord BufferVal.domain
  refine ⟨fun hc d iv hd => ?_, fun hc d dv hd => Or.inr (hc d dv.bounds (by simp only [List.getElem?_map, hd, Option.map_some]))⟩
  rw [List.getElem?_map, Option.map_eq_some_iff] at hd; obtain ⟨dv, hb, rfl⟩ := hd
  exact (hc d dv hb).resolve_left (hNb dv (List.mem_of_getElem? hb))

theorem isEmpty_iff_no_coord {b : BufferVal} (hNb : NonBroadcast b) :
    b.isEmpty = true ↔ ∀ c : Coord, ¬ b.ContainsCoord c := by
  unfold BufferVal.isEmpty; rw [List.any_eq_true]
  refine ⟨fun ⟨d, hd, hEmp⟩ c hc => ?_, fun hNo => ?_⟩
  · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hd
    have hBnd := (hc i d (by rw [List.getElem?_eq_getElem hi, hgi])).resolve_left (hNb d hd)
    simp only [DimVal.isEmpty, decide_eq_true_eq] at hEmp; omega
  · by_contra hAll; push Not at hAll
    refine hNo (b.dims.map (·.min)) fun i d hd => Or.inr ?_
    have hNe := hAll d (List.mem_of_getElem? hd); rw [ne_eq, DimVal.isEmpty, decide_eq_true_eq] at hNe
    simp only [List.getD_eq_getElem?_getD, List.getElem?_map, hd, Option.map_some, Option.getD_some]; omega

/-! ### `CoordMapInRange` & Congruence Lemmas -/

theorem axisExpr_eval_congr {ae : AxisExpr} {c₁ c₂ : Coord}
    (h : ∀ p ∈ ae.terms, c₁.getD p.1 0 = c₂.getD p.1 0) : ae.eval c₁ = ae.eval c₂ := by
  unfold AxisExpr.eval; congr 1
  suffices ∀ (ts : List (Nat × Int)) (acc : Int), (∀ p ∈ ts, c₁.getD p.1 0 = c₂.getD p.1 0) →
      ts.foldl (fun a (d, s) => a + s * c₁.getD d 0) acc =
      ts.foldl (fun a (d, s) => a + s * c₂.getD d 0) acc from this ae.terms 0 h
  intro ts; induction ts with
  | nil => exact fun _ _ => rfl
  | cons p _ ih => intro acc hp; simp only [List.foldl_cons, hp p List.mem_cons_self]; exact ih _ fun q hq => hp q (List.mem_cons_of_mem _ hq)

theorem toAllocCoord_congr {b : BufferVal} (hr : CoordMapInRange b) {c₁ c₂ : Coord}
    (h : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) : b.toAllocCoord c₁ = b.toAllocCoord c₂ :=
  List.map_congr_left fun ae hae => axisExpr_eval_congr fun p hp => h p.1 (hr ae hae p hp)

theorem ContainsCoord_congr (b : BufferVal) {c₁ c₂ : Coord}
    (h : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) : b.ContainsCoord c₁ ↔ b.ContainsCoord c₂ :=
  ⟨fun hc i d hd => h i (List.getElem?_eq_some_iff.mp hd).1 ▸ hc i d hd,
   fun hc i d hd => (h i (List.getElem?_eq_some_iff.mp hd).1).symm ▸ hc i d hd⟩

theorem containsCoord_congr (b : BufferVal) {c₁ c₂ : Coord}
    (h : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) : b.containsCoord c₁ = b.containsCoord c₂ :=
  Bool.eq_iff_iff.mpr ((containsCoord_iff b c₁).trans ((ContainsCoord_congr b h).trans (containsCoord_iff b c₂).symm))

theorem readBuf_congr (h : Heap) {b : BufferVal} (hr : CoordMapInRange b) {c₁ c₂ : Coord}
    (heq : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0) : h.readBuf b c₁ = h.readBuf b c₂ := by
  unfold Heap.readBuf; rw [containsCoord_congr b heq, toAllocCoord_congr hr heq]

theorem coordMapInRange_identity (dims : List DimVal) (backing : BufBacking) (es : Int) :
    CoordMapInRange ⟨backing, es, dims, CoordMap.identity dims.length⟩ := by
  intro ae hae p hp; simp only [CoordMap.identity, List.mem_map, List.mem_range] at hae
  obtain ⟨d, hd, rfl⟩ := hae; simp only [AxisExpr.var, List.mem_singleton] at hp; exact hp ▸ hd

theorem coordMapInRange_ofConst (cb : ConstBuffer) : CoordMapInRange (BufferVal.ofConst cb) :=
  coordMapInRange_identity cb.dims (.const cb) cb.elemSize

theorem coordMapInRange_alloc (h : Heap) (dims : List DimVal) (es : Int) (st : MemoryType) :
    CoordMapInRange (h.alloc dims es st).2.1 := coordMapInRange_identity dims _ es

theorem foldCoord_congr (dims : List DimVal) {c₁ c₂ : Coord}
    (h : ∀ d < dims.length, c₁.getD d 0 = c₂.getD d 0) : foldCoord dims c₁ = foldCoord dims c₂ :=
  List.ext_getElem (by simp only [foldCoord, List.length_map, List.length_zipIdx]) fun d hd _ => by
    simp only [foldCoord, List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
    rw [h d (by simp only [foldCoord, List.length_map, List.length_zipIdx] at hd; exact hd)]

theorem toAllocCoord_identity_getD {b : BufferVal} (hCM : b.coordMap = CoordMap.identity b.rank)
    (c : Coord) {d : Nat} (hd : d < b.rank) : (b.toAllocCoord c).getD d 0 = c.getD d 0 := by
  simp only [BufferVal.toAllocCoord, hCM, CoordMap.eval, CoordMap.identity, List.getD_eq_getElem?_getD,
    List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.getD_some, AxisExpr.eval_var]

/-- Folded ring-buffer injectivity over an active coordinate window. -/
theorem foldCoord_eq_imp_coord_eq_of_window {allocDims : List DimVal} {c₁ c₂ : Coord}
    (hNb : ∀ d ∈ allocDims, d.stride ≠ 0)
    (hWin : ∀ (d : Nat) (dv : DimVal), allocDims[d]? = some dv → dv.foldFactor > 0 →
      ∃ lo hi : Int, lo ≤ c₁.getD d 0 ∧ c₁.getD d 0 ≤ hi ∧
        lo ≤ c₂.getD d 0 ∧ c₂.getD d 0 ≤ hi ∧ hi - lo + 1 ≤ dv.foldFactor)
    (hFold : foldCoord allocDims c₁ = foldCoord allocDims c₂) :
    ∀ d < allocDims.length, c₁.getD d 0 = c₂.getD d 0 := by
  intro d hd; have hEq := congrArg (·[d]?) hFold
  have hStr : (allocDims[d].stride == 0) = false := beq_false_of_ne (hNb _ (List.getElem_mem hd))
  simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hd,
    Nat.zero_add, Option.map_some, Option.some.injEq, DimVal.slotCoord, hStr, Bool.false_eq_true, ↓reduceIte] at hEq
  split at hEq
  · obtain ⟨_, _, _, _, _, _, _⟩ := hWin d allocDims[d] (List.getElem?_eq_getElem hd) ‹_›
    exact eq_of_slinkyMod_eq_of_dist_lt ‹_› (by omega) (by omega) hEq
  · exact hEq

/-- A buffer view with `CoordMap.identity` whose `dims` have `extent ≤ allocDims[d].foldFactor`
    on every folded dimension satisfies `InjectiveStorage b allocDims`. -/
theorem injectiveStorage_folded_of_extent_le {b : BufferVal} {allocDims : List DimVal}
    (hCM : b.coordMap = CoordMap.identity b.rank) (hLen : b.rank = allocDims.length)
    (hNbA : ∀ d ∈ allocDims, d.stride ≠ 0) (hNbB : NonBroadcast b)
    (hExt : ∀ (d : Nat) (dvB dvA : DimVal),
      b.dims[d]? = some dvB → allocDims[d]? = some dvA → dvA.foldFactor > 0 → dvB.extent ≤ dvA.foldFactor) :
    InjectiveStorage b allocDims := by
  intro c₁ c₂ hc₁ hc₂ hFold d hd
  have hEq (c) : foldCoord allocDims (b.toAllocCoord c) = foldCoord allocDims c :=
    foldCoord_congr allocDims fun i hi => toAllocCoord_identity_getD hCM c (by omega)
  rw [hEq, hEq] at hFold
  refine foldCoord_eq_imp_coord_eq_of_window hNbA (fun i dvA hiA hF => ?_) hFold d (by omega)
  have hiB : i < b.dims.length := by have := (List.getElem?_eq_some_iff.mp hiA).1; unfold BufferVal.rank at hLen; omega
  have hStrB := hNbB _ (List.getElem_mem hiB)
  have ⟨h1a, h1b⟩ := (hc₁ i b.dims[i] (List.getElem?_eq_getElem hiB)).resolve_left hStrB
  have ⟨h2a, h2b⟩ := (hc₂ i b.dims[i] (List.getElem?_eq_getElem hiB)).resolve_left hStrB
  have hE := hExt i b.dims[i] dvA (List.getElem?_eq_getElem hiB) hiA hF
  simp only [DimVal.extent, show b.dims[i].min ≤ b.dims[i].max by omega, ↓reduceIte] at hE
  exact ⟨b.dims[i].min, b.dims[i].max, h1a, h1b, h2a, h2b, hE⟩

theorem injectiveStorage_identity_unfolded (dims : List DimVal) (backing : BufBacking) (es : Int)
    (hNb : ∀ d ∈ dims, d.stride ≠ 0) (hUnf : ∀ d ∈ dims, d.foldFactor ≤ 0) :
    InjectiveStorage ⟨backing, es, dims, CoordMap.identity dims.length⟩ dims :=
  injectiveStorage_folded_of_extent_le rfl rfl hNb hNb fun _ _ dvA _ hA hF => by
    have := hUnf dvA (List.mem_of_getElem? hA); omega

theorem nonSelfAliased_of_fold_ge_extent {b : BufferVal}
    (hBound : ∀ (d : Nat) (dv : DimVal), b.dims[d]? = some dv →
      dv.stride = 0 ∨ dv.foldFactor ≤ 0 ∨ dv.extent ≤ dv.foldFactor) : NonSelfAliased b :=
  fun _ hdv => let ⟨d, hd, h⟩ := List.getElem_of_mem hdv; h ▸ hBound d b.dims[d] (List.getElem?_eq_getElem hd)

/-- Every dimension `d` of `b.dims` lies inside the optional bounds `eBox[d]?`. -/
def DimBoundedByBox (b : BufferVal) (eBox : List (Option Int × Option Int)) : Prop :=
  ∀ (d : Nat) (dv : DimVal) (lo? hi? : Option Int),
    b.dims[d]? = some dv → eBox[d]? = some (lo?, hi?) →
    (∀ lo, lo? = some lo → lo ≤ dv.min) ∧ (∀ hi, hi? = some hi → dv.max ≤ hi)

/-! ### `cropDim` and `cropBuffer` Lemmas -/

theorem cropDim_dim_props (b : BufferVal) (d : Nat) (lo hi : Int) (i : Nat) :
    ((b.cropDim d lo hi).dims[i]?).map (·.stride) = (b.dims[i]?).map (·.stride) ∧
    ((b.cropDim d lo hi).dims[i]?).map (·.foldFactor) = (b.dims[i]?).map (·.foldFactor) ∧
    (∀ dv dv', b.dims[i]? = some dv → (b.cropDim d lo hi).dims[i]? = some dv' →
      dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent) ∧
    (i = d → ∀ dv', (b.cropDim d lo hi).dims[i]? = some dv' → lo ≤ dv'.min ∧ dv'.max ≤ hi) := by
  unfold BufferVal.cropDim; split
  · rename_i hd; by_cases hid : i = d
    · subst hid
      simp only [List.getElem?_set_self hd, List.getElem?_eq_getElem hd, Option.map_some, Option.some.injEq, forall_const, true_and]
      exact ⟨by rintro _ _ rfl rfl; exact ⟨le_max_right _ _, min_le_right _ _, by simp only [DimVal.extent]; split <;> split <;> omega⟩,
        by rintro _ rfl; exact ⟨le_max_left _ _, min_le_left _ _⟩⟩
    · simp only [List.getElem?_set_ne (Ne.symm hid), true_and]
      exact ⟨fun _ _ h1 h2 => by rw [h1, Option.some.injEq] at h2; subst h2; exact ⟨le_refl _, le_refl _, le_refl _⟩, fun h => absurd h hid⟩
  · exact ⟨rfl, rfl, fun _ _ h1 h2 => by rw [h1, Option.some.injEq] at h2; subst h2; exact ⟨le_refl _, le_refl _, le_refl _⟩,
      fun h _ h2 => by subst h; have := (List.getElem?_eq_some_iff.mp h2).1; omega⟩

private theorem cropDim_mem_props {b : BufferVal} {d : Nat} {lo hi : Int} {dv' : DimVal}
    (h : dv' ∈ (b.cropDim d lo hi).dims) :
    ∃ dv ∈ b.dims, dv'.stride = dv.stride ∧ dv'.foldFactor = dv.foldFactor ∧ dv'.extent ≤ dv.extent := by
  obtain ⟨i, hi', rfl⟩ := List.getElem_of_mem h
  have hiB : i < b.dims.length := by have := BufferVal.cropDim_rank b d lo hi; unfold BufferVal.rank at this; omega
  obtain ⟨hS, hF, hM, _⟩ := cropDim_dim_props b d lo hi i
  simp only [List.getElem?_eq_getElem hi', List.getElem?_eq_getElem hiB, Option.map_some, Option.some.injEq] at hS hF
  exact ⟨b.dims[i], List.getElem_mem hiB, hS, hF, (hM _ _ (List.getElem?_eq_getElem hiB) (List.getElem?_eq_getElem hi')).2.2⟩

theorem cropDim_nonBroadcast {b : BufferVal} (hNb : NonBroadcast b) (d : Nat) (lo hi : Int) :
    NonBroadcast (b.cropDim d lo hi) := fun _ h => let ⟨dv, hdv, hS, _⟩ := cropDim_mem_props h; hS ▸ hNb dv hdv

theorem cropDim_nonSelfAliased {b : BufferVal} (hNsa : NonSelfAliased b) (d : Nat) (lo hi : Int) :
    NonSelfAliased (b.cropDim d lo hi) := fun _ h => by
  obtain ⟨dv, hdv, hS, hF, hE⟩ := cropDim_mem_props h; have := hNsa dv hdv; rw [hS, hF]; omega

theorem coordMapInRange_cropDim {b : BufferVal} (hr : CoordMapInRange b) (d : Nat) (lo hi : Int) :
    CoordMapInRange (b.cropDim d lo hi) := fun ae hae p hp => by
  rw [BufferVal.cropDim_rank]; exact hr ae (BufferVal.cropDim_coordMap b d lo hi ▸ hae) p hp

theorem cropDim_backing_cases (b : BufferVal) (d : Nat) (lo hi : Int) :
    (b.cropDim d lo hi).backing = b.backing ∨ (b.cropDim d lo hi).backing = .none := by
  unfold BufferVal.cropDim; split; · dsimp only; split <;> [exact Or.inr rfl; exact Or.inl rfl]
  · exact Or.inl rfl

theorem cropDim_containsCoord_iff {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (hStr : b.dims[d].stride ≠ 0) (lo hi : Int) (c : Coord) :
    (b.cropDim d lo hi).ContainsCoord c ↔ b.ContainsCoord c ∧ lo ≤ c.getD d 0 ∧ c.getD d 0 ≤ hi := by
  simp only [BufferVal.cropDim, BufferVal.ContainsCoord, hd, ↓reduceDIte]
  refine ⟨fun hc => ?_, fun ⟨hc, hlo, hhi⟩ i dv hi' => ?_⟩
  · have hD := (hc d _ (List.getElem?_set_self hd)).resolve_left hStr; dsimp only at hD
    refine ⟨fun i dv hi' => ?_, by omega⟩
    by_cases hid : i = d
    · subst hid; rw [List.getElem?_eq_getElem hd, Option.some.injEq] at hi'; subst hi'; right; omega
    · exact hc i dv (by rwa [List.getElem?_set_ne (Ne.symm hid)])
  · by_cases hid : i = d
    · subst hid; rw [List.getElem?_set_self hd, Option.some.injEq] at hi'; subst hi'
      have := (hc i _ (List.getElem?_eq_getElem hd)).resolve_left hStr; right; dsimp only; omega
    · rw [List.getElem?_set_ne (Ne.symm hid)] at hi'; exact hc i dv hi'

theorem cropDim_backing_eq_of_contains {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (hStr : b.dims[d].stride ≠ 0) (lo hi : Int) {c : Coord} (hc : (b.cropDim d lo hi).ContainsCoord c) :
    (b.cropDim d lo hi).backing = b.backing := by
  unfold BufferVal.ContainsCoord at hc; unfold BufferVal.cropDim at hc ⊢; simp only [hd, ↓reduceDIte] at hc ⊢
  have hB := (hc d _ (List.getElem?_set_self hd)).resolve_left hStr; dsimp only at hB
  simp only [show ¬ (min hi b.dims[d].max < max lo b.dims[d].min) by omega, ↓reduceIte]

theorem injectiveStorage_cropDim {b : BufferVal} {allocDims : List DimVal}
    (hInj : InjectiveStorage b allocDims) (hNb : NonBroadcast b) (d : Nat) (lo hi : Int) :
    InjectiveStorage (b.cropDim d lo hi) allocDims := by
  intro c₁ c₂ h1 h2 hfold k hk
  rw [BufferVal.cropDim_rank] at hk; simp only [BufferVal.toAllocCoord, BufferVal.cropDim_coordMap] at hfold
  by_cases hd : d < b.dims.length
  · have hStr := hNb _ (List.getElem_mem hd)
    exact hInj c₁ c₂ ((cropDim_containsCoord_iff hd hStr lo hi c₁).mp h1).1 ((cropDim_containsCoord_iff hd hStr lo hi c₂).mp h2).1 hfold k hk
  · simp only [BufferVal.cropDim, hd, ↓reduceDIte] at h1 h2; exact hInj c₁ c₂ h1 h2 hfold k hk

theorem cropDim_readBuf_eq (h : Heap) {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (hStr : b.dims[d].stride ≠ 0) (lo hi : Int) {c : Coord} (hc : (b.cropDim d lo hi).ContainsCoord c) :
    h.readBuf (b.cropDim d lo hi) c = h.readBuf b c :=
  readBuf_eq_of_view h hc ((cropDim_containsCoord_iff hd hStr lo hi c).mp hc).1
    (BufferVal.cropDim_coordMap ..) (cropDim_backing_eq_of_contains hd hStr lo hi hc)

private abbrev cropStep (cur : BufferVal) : (Option Int × Option Int) × Nat → BufferVal
  | ((lo?, hi?), d) => if lo?.isSome || hi?.isSome then cur.cropDim d (lo?.getD (cur.dim d).min) (hi?.getD (cur.dim d).max) else cur

private theorem cropFoldl_inv {P : BufferVal → BufferVal → Prop} (hrefl : ∀ b, P b b)
    (htrans : ∀ a b c, P a b → P b c → P a c) (hstep : ∀ b d lo hi, P b (b.cropDim d lo hi))
    (ps : List ((Option Int × Option Int) × Nat)) (b : BufferVal) : P b (ps.foldl cropStep b) := by
  induction ps generalizing b with
  | nil => exact hrefl b
  | cons p _ ih =>
    rcases p with ⟨⟨lo?, hi?⟩, d⟩; simp only [List.foldl_cons, cropStep]
    split; · exact htrans _ _ _ (hstep b d _ _) (ih _)
    · exact ih b

theorem cropBuffer_rank (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).rank = b.rank :=
  cropFoldl_inv (P := fun a b => b.rank = a.rank) (fun _ => rfl) (fun _ _ _ h1 h2 => h2.trans h1) BufferVal.cropDim_rank _ b

theorem cropBuffer_coordMap (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).coordMap = b.coordMap :=
  cropFoldl_inv (P := fun a b => b.coordMap = a.coordMap) (fun _ => rfl) (fun _ _ _ h1 h2 => h2.trans h1) BufferVal.cropDim_coordMap _ b

theorem coordMapInRange_cropBuffer {b : BufferVal} (hr : CoordMapInRange b)
    (bounds : List (Option Int × Option Int)) : CoordMapInRange (b.cropBuffer bounds) := fun ae hae p hp => by
  rw [cropBuffer_rank]; exact hr ae (cropBuffer_coordMap b bounds ▸ hae) p hp

theorem cropBuffer_nonBroadcast {b : BufferVal} (hNb : NonBroadcast b)
    (bounds : List (Option Int × Option Int)) : NonBroadcast (b.cropBuffer bounds) :=
  cropFoldl_inv (P := fun a b => NonBroadcast a → NonBroadcast b) (fun _ h => h)
    (fun _ _ _ h1 h2 h => h2 (h1 h)) (fun _ d lo hi h => cropDim_nonBroadcast h d lo hi) _ b hNb

theorem cropBuffer_nonSelfAliased {b : BufferVal} (hNsa : NonSelfAliased b)
    (bounds : List (Option Int × Option Int)) : NonSelfAliased (b.cropBuffer bounds) :=
  cropFoldl_inv (P := fun a b => NonSelfAliased a → NonSelfAliased b) (fun _ h => h)
    (fun _ _ _ h1 h2 h => h2 (h1 h)) (fun _ d lo hi h => cropDim_nonSelfAliased h d lo hi) _ b hNsa

theorem cropBuffer_backing_cases (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).backing = b.backing ∨ (b.cropBuffer bounds).backing = .none :=
  cropFoldl_inv (P := fun a b => b.backing = a.backing ∨ b.backing = .none) (fun _ => Or.inl rfl)
    (fun _ _ _ h1 h2 => h2.elim (· ▸ h1) Or.inr) cropDim_backing_cases _ b

private theorem cropFoldl_dim_base (ps : List ((Option Int × Option Int) × Nat)) (b : BufferVal) (i : Nat) :
    ((ps.foldl cropStep b).dims[i]?).map (·.stride) = (b.dims[i]?).map (·.stride) ∧
    ((ps.foldl cropStep b).dims[i]?).map (·.foldFactor) = (b.dims[i]?).map (·.foldFactor) ∧
    (∀ dv dv', b.dims[i]? = some dv → (ps.foldl cropStep b).dims[i]? = some dv' →
      dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent) :=
  cropFoldl_inv (P := fun a c =>
    (c.dims[i]?).map (·.stride) = (a.dims[i]?).map (·.stride) ∧
    (c.dims[i]?).map (·.foldFactor) = (a.dims[i]?).map (·.foldFactor) ∧
    (∀ dv dv', a.dims[i]? = some dv → c.dims[i]? = some dv' → dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent))
    (fun _ => ⟨rfl, rfl, fun _ _ h1 h2 => by rw [h1, Option.some.injEq] at h2; subst h2; exact ⟨le_refl _, le_refl _, le_refl _⟩⟩)
    (fun _ m _ ⟨hS1, hF1, hM1⟩ ⟨hS2, hF2, hM2⟩ => ⟨hS2.trans hS1, hF2.trans hF1, fun dv dv' ha hc => by
      cases hm : m.dims[i]? with
      | none => simp only [hm, ha, Option.map_none, Option.map_some, reduceCtorEq] at hS1
      | some dvm =>
        obtain ⟨a1, a2, a3⟩ := hM1 dv dvm ha hm; obtain ⟨b1, b2, b3⟩ := hM2 dvm dv' hm hc
        exact ⟨le_trans a1 b1, le_trans b2 a2, le_trans b3 a3⟩⟩)
    (fun a d lo hi => let p := cropDim_dim_props a d lo hi i; ⟨p.1, p.2.1, p.2.2.1⟩) ps b

private theorem option_getD_stride {o₁ o₂ : Option DimVal} (h : o₁.map (·.stride) = o₂.map (·.stride)) :
    (o₁.getD DimVal.broadcast).stride = (o₂.getD DimVal.broadcast).stride := by
  cases o₁ <;> cases o₂ <;> first | rfl | exact Option.some.inj h | cases h

private theorem cropFoldl_contains_and_backing (ps : List ((Option Int × Option Int) × Nat)) (cur : BufferVal)
    (hInv : ∀ p ∈ ps, p.2 < cur.rank ∧ ((p.1.1.isSome || p.1.2.isSome) = true → (cur.dim p.2).stride ≠ 0)) :
    (∀ c : Coord, (ps.foldl cropStep cur).ContainsCoord c ↔ cur.ContainsCoord c ∧
      ∀ p ∈ ps, (∀ lo, p.1.1 = some lo → lo ≤ c.getD p.2 0) ∧ (∀ hi, p.1.2 = some hi → c.getD p.2 0 ≤ hi)) ∧
    (∀ c : Coord, (ps.foldl cropStep cur).ContainsCoord c → (ps.foldl cropStep cur).backing = cur.backing) := by
  induction ps generalizing cur with
  | nil => exact ⟨fun _ => by simp only [List.foldl_nil, List.not_mem_nil, false_implies, implies_true, and_true], fun _ _ => rfl⟩
  | cons p rest ih =>
    rcases p with ⟨⟨lo?, hi?⟩, d⟩; simp only [List.foldl_cons, cropStep]; split
    · rename_i hnt; obtain ⟨hd, hsd⟩ := hInv _ List.mem_cons_self
      have hStr : cur.dims[d].stride ≠ 0 := buf_dim_eq_getElem hd ▸ hsd hnt
      set cur1 := cur.cropDim d (lo?.getD (cur.dim d).min) (hi?.getD (cur.dim d).max)
      have hIH := ih cur1 fun q hq => by
        rw [BufferVal.cropDim_rank]
        have hSt : (cur1.dim q.2).stride = (cur.dim q.2).stride := by
          simp only [BufferVal.dim, List.getD_eq_getElem?_getD]; exact option_getD_stride (cropDim_dim_props cur d _ _ q.2).1
        rw [hSt]; exact hInv q (List.mem_cons_of_mem _ hq)
      have hStep (c : Coord) : cur1.ContainsCoord c ↔ cur.ContainsCoord c ∧
          (∀ lo, lo? = some lo → lo ≤ c.getD d 0) ∧ (∀ hi, hi? = some hi → c.getD d 0 ≤ hi) := by
        rw [cropDim_containsCoord_iff hd hStr, buf_dim_eq_getElem hd]
        refine ⟨fun ⟨hc, h1, h2⟩ => ⟨hc, fun lo hlo => by rw [hlo] at h1; exact h1, fun hi hhi => by rw [hhi] at h2; exact h2⟩,
          fun ⟨hc, h1, h2⟩ => ?_⟩
        have ⟨hO1, hO2⟩ := (hc d cur.dims[d] (List.getElem?_eq_getElem hd)).resolve_left hStr
        exact ⟨hc, by cases lo? with | none => exact hO1 | some lo => exact h1 lo rfl,
          by cases hi? with | none => exact hO2 | some hi => exact h2 hi rfl⟩
      exact ⟨fun c => by rw [hIH.1 c, hStep c]; simp only [List.mem_cons, forall_eq_or_imp, and_assoc],
        fun c hc => (hIH.2 c hc).trans (cropDim_backing_eq_of_contains hd hStr _ _ ((hIH.1 c).mp hc).1)⟩
    · rename_i hnt
      have ⟨h1, h2⟩ : lo? = none ∧ hi? = none := by cases lo? <;> cases hi? <;> first | exact ⟨rfl, rfl⟩ | exact absurd rfl hnt
      have hIH := ih cur fun q hq => hInv q (List.mem_cons_of_mem _ hq)
      exact ⟨fun c => by rw [hIH.1 c]; simp only [List.mem_cons, forall_eq_or_imp, h1, h2, reduceCtorEq, false_implies, implies_true, and_true, true_and], hIH.2⟩

/-- Generalized `cropBuffer` characterization: holds whenever every constrained dimension
    in `bounds` is `< b.rank` and has non-zero stride in `b`. -/
theorem cropBuffer_containsCoord_and_backing {b : BufferVal} {bounds : List (Option Int × Option Int)}
    (hLen : bounds.length ≤ b.rank)
    (hStr : ∀ (d : Nat) (lo? hi? : Option Int), bounds[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (b.dim d).stride ≠ 0) :
    (∀ c : Coord, (b.cropBuffer bounds).ContainsCoord c ↔ b.ContainsCoord c ∧ MathBuf.CoordInOptBox bounds c) ∧
    (∀ c : Coord, (b.cropBuffer bounds).ContainsCoord c → (b.cropBuffer bounds).backing = b.backing) := by
  have ⟨hC, hB⟩ := cropFoldl_contains_and_backing bounds.zipIdx b fun ⟨⟨lo?, hi?⟩, d⟩ hp =>
    let hget := mem_zipIdx_iff.mp hp; ⟨Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hget).1 hLen, hStr d lo? hi? hget⟩
  refine ⟨fun c => (hC c).trans ?_, hB⟩
  simp only [MathBuf.CoordInOptBox, Prod.forall, mem_zipIdx_iff]
  exact ⟨fun ⟨h1, h2⟩ => ⟨h1, fun d lo? hi? hd => h2 lo? hi? d hd⟩, fun ⟨h1, h2⟩ => ⟨h1, fun lo? hi? d hd => h2 d lo? hi? hd⟩⟩

theorem cropBuffer_readBuf_eq (h : Heap) {b : BufferVal} {bounds : List (Option Int × Option Int)}
    (hLen : bounds.length ≤ b.rank)
    (hStr : ∀ (d : Nat) (lo? hi? : Option Int), bounds[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (b.dim d).stride ≠ 0)
    {c : Coord} (hc : (b.cropBuffer bounds).ContainsCoord c) : h.readBuf (b.cropBuffer bounds) c = h.readBuf b c :=
  let ⟨hCont, hBack⟩ := cropBuffer_containsCoord_and_backing hLen hStr
  readBuf_eq_of_view h hc ((hCont c).mp hc).1 (cropBuffer_coordMap ..) (hBack c hc)

theorem injectiveStorage_cropBuffer {b : BufferVal} {allocDims : List DimVal}
    (hInj : InjectiveStorage b allocDims) (hNb : NonBroadcast b)
    (bounds : List (Option Int × Option Int)) (hLen : bounds.length ≤ b.rank) :
    InjectiveStorage (b.cropBuffer bounds) allocDims := by
  obtain ⟨hCont, _⟩ := cropBuffer_containsCoord_and_backing hLen fun d _ _ hd _ =>
    let hlt : d < b.dims.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hd).1 hLen
    buf_dim_eq_getElem hlt ▸ hNb _ (List.getElem_mem hlt)
  intro c₁ c₂ h1 h2 hfold k hk
  rw [cropBuffer_rank] at hk; simp only [BufferVal.toAllocCoord, cropBuffer_coordMap] at hfold
  exact hInj c₁ c₂ ((hCont c₁).mp h1).1 ((hCont c₂).mp h2).1 hfold k hk

theorem cropBuffer_dim_props (b : BufferVal) (bounds : List (Option Int × Option Int)) (i : Nat) :
    ((b.cropBuffer bounds).dims[i]?).map (·.stride) = (b.dims[i]?).map (·.stride) ∧
    ((b.cropBuffer bounds).dims[i]?).map (·.foldFactor) = (b.dims[i]?).map (·.foldFactor) ∧
    (∀ dv dv', b.dims[i]? = some dv → (b.cropBuffer bounds).dims[i]? = some dv' →
      dv.min ≤ dv'.min ∧ dv'.max ≤ dv.max ∧ dv'.extent ≤ dv.extent) ∧
    (∀ lo? hi? dv', bounds[i]? = some (lo?, hi?) → (b.cropBuffer bounds).dims[i]? = some dv' →
      (∀ lo, lo? = some lo → lo ≤ dv'.min) ∧ (∀ hi, hi? = some hi → dv'.max ≤ hi)) := by
  obtain ⟨hS, hF, hM⟩ := cropFoldl_dim_base bounds.zipIdx b i
  refine ⟨hS, hF, hM, fun lo? hi? dv' hget hres => ?_⟩
  have hi : i < bounds.zipIdx.length := by simp only [List.length_zipIdx, (List.getElem?_eq_some_iff.mp hget).1]
  have hSplit : bounds.zipIdx = bounds.zipIdx.take i ++ ((lo?, hi?), i) :: bounds.zipIdx.drop (i + 1) := by
    rw [← show bounds.zipIdx[i] = ((lo?, hi?), i) by simp only [List.getElem_zipIdx, Nat.zero_add, (List.getElem?_eq_some_iff.mp hget).2],
      ← List.drop_eq_getElem_cons hi, List.take_append_drop]
  change (bounds.zipIdx.foldl cropStep b).dims[i]? = some dv' at hres
  rw [hSplit, List.foldl_append, List.foldl_cons] at hres
  set b1 := (bounds.zipIdx.take i).foldl cropStep b
  have ⟨hS2, _, hM2⟩ := cropFoldl_dim_base (bounds.zipIdx.drop (i + 1)) (cropStep b1 ((lo?, hi?), i)) i
  cases hb2 : (cropStep b1 ((lo?, hi?), i)).dims[i]? with
  | none => simp only [hb2, hres, Option.map_none, Option.map_some, reduceCtorEq] at hS2
  | some dv2 =>
    obtain ⟨hM1, hM2, _⟩ := hM2 dv2 dv' hb2 hres; dsimp only [cropStep] at hb2; split at hb2
    · obtain ⟨hL, hH⟩ := (cropDim_dim_props b1 i _ _ i).2.2.2 rfl dv2 hb2
      exact ⟨fun lo hlo => le_trans (by rw [hlo] at hL; exact hL) hM1, fun hi hhi => le_trans hM2 (by rw [hhi] at hH; exact hH)⟩
    · rename_i hNot
      exact ⟨fun lo hlo => absurd (by simp only [hlo, Option.isSome_some, Bool.true_or]) hNot,
             fun hi hhi => absurd (by simp only [hhi, Option.isSome_some, Bool.or_true]) hNot⟩

/-! ### `sliceDim` and `sliceBuffer` Lemmas -/

/-- Insert `v` at index `d` of coordinate `c` (padding shorter `c` with `0` up to `d`). -/
def insertCoordAt (d : Nat) (v : Int) (c : Coord) : Coord :=
  (List.range d).map (fun i => c.getD i 0) ++ [v] ++ c.drop d

theorem insertCoordAt_getD_lt {d i : Nat} (hi : i < d) (v : Int) (c : Coord) :
    (insertCoordAt d v c).getD i 0 = c.getD i 0 := by
  unfold insertCoordAt
  rw [List.getD_eq_getElem?_getD, List.append_assoc, List.getElem?_append_left (by simp only [List.length_map, List.length_range, hi])]
  simp only [List.getElem?_map, List.getElem?_range hi, Option.map_some, Option.getD_some]

theorem insertCoordAt_getD_eq (d : Nat) (v : Int) (c : Coord) : (insertCoordAt d v c).getD d 0 = v := by
  unfold insertCoordAt
  rw [List.getD_eq_getElem?_getD, List.append_assoc, List.getElem?_append_right (by simp only [List.length_map, List.length_range, Nat.le_refl])]
  simp only [List.length_map, List.length_range, Nat.sub_self, List.cons_append, List.getElem?_cons_zero, Option.getD_some]

theorem insertCoordAt_getD_gt {d i : Nat} (hi : d < i) (v : Int) (c : Coord) :
    (insertCoordAt d v c).getD i 0 = c.getD (i - 1) 0 := by
  simp only [insertCoordAt, List.getD_eq_getElem?_getD]
  have h1 : ((List.range d).map (fun j => c[j]?.getD 0) ++ [v]).length = d + 1 := by
    simp only [List.length_append, List.length_map, List.length_range, List.length_singleton]
  rw [List.getElem?_append_right (by omega), h1, List.getElem?_drop, show d + (i - (d + 1)) = i - 1 by omega]

theorem insertCoordAt_zero (v : Int) (c : Coord) : insertCoordAt 0 v c = v :: c := by
  simp only [insertCoordAt, List.range_zero, List.map_nil, List.nil_append, List.drop_zero, List.singleton_append]

theorem insertCoordAt_succ (d : Nat) (v : Int) (x : Int) (xs : Coord) :
    insertCoordAt (d + 1) v (x :: xs) = x :: insertCoordAt d v xs := by
  simp only [insertCoordAt, List.range_succ_eq_map, List.map_cons, List.getD_cons_zero,
    List.map_map, Function.comp_def, List.getD_cons_succ, List.cons_append, List.drop_succ_cons]

private theorem sliceDim_foldl_spec (d : Nat) (atVal : Int) (ts : List (Nat × Int)) (init : AxisExpr) :
    let res := ts.foldl (fun acc (k, s) =>
      if k == d then { acc with offset := acc.offset + s * atVal }
      else if k > d then { acc with terms := acc.terms ++ [(k - 1, s)] }
      else { acc with terms := acc.terms ++ [(k, s)] }) init
    (∀ c, res.eval c = init.eval c + ts.foldl (fun acc (k, s) => acc + s * (insertCoordAt d atVal c).getD k 0) 0) ∧
    (∀ q ∈ res.terms, q ∈ init.terms ∨ ∃ k s, (k, s) ∈ ts ∧ k ≠ d ∧ q = (if k > d then k - 1 else k, s)) := by
  induction ts generalizing init with
  | nil => exact ⟨fun _ => by simp only [List.foldl_nil, Int.add_zero], fun _ hq => Or.inl hq⟩
  | cons p rest ih =>
    rcases p with ⟨k, s⟩; simp only [List.foldl_cons]
    split_ifs with hkd hgt
    · obtain ⟨hE, hM⟩ := ih { init with offset := init.offset + s * atVal }
      refine ⟨fun c => ?_, fun q hq => (hM q hq).imp_right fun ⟨k', s', hm, hne, he⟩ => ⟨k', s', List.mem_cons_of_mem _ hm, hne, he⟩⟩
      have hShift := foldl_terms_add rest (insertCoordAt d atVal c) (s * (insertCoordAt d atVal c).getD k 0) 0
      simp only [Int.zero_add, Int.add_zero] at hShift ⊢; rw [hE c, hShift, beq_iff_eq.mp hkd, insertCoordAt_getD_eq]; unfold AxisExpr.eval; dsimp only; omega
    all_goals
      have hne : k ≠ d := beq_eq_false_iff_ne.mp (Bool.eq_false_iff.mpr hkd)
      obtain ⟨hE, hM⟩ := ih _
      refine ⟨fun c => ?_, fun q hq => ?_⟩
      · have hShift := foldl_terms_add rest (insertCoordAt d atVal c) (s * (insertCoordAt d atVal c).getD k 0) 0
        simp only [Int.zero_add, Int.add_zero] at hShift ⊢; rw [hE c, hShift]
        first | rw [insertCoordAt_getD_gt hgt] | rw [insertCoordAt_getD_lt (by omega)]
        unfold AxisExpr.eval; simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]; omega
      · rcases hM q hq with h | ⟨k', s', hm, hne', he⟩
        · rcases List.mem_append.mp h with h1 | h2
          · exact Or.inl h1
          · exact Or.inr ⟨k, s, List.mem_cons_self, hne, by rw [List.mem_singleton.mp h2]; simp only [hgt, ↓reduceIte]⟩
        · exact Or.inr ⟨k', s', List.mem_cons_of_mem _ hm, hne', he⟩

theorem axisExpr_sliceDim_eval (ae : AxisExpr) (d : Nat) (atVal : Int) (c : Coord) :
    (ae.sliceDim d atVal).eval c = ae.eval (insertCoordAt d atVal c) := by
  simpa only [AxisExpr.sliceDim, AxisExpr.eval, List.foldl_nil, Int.add_zero] using
    (sliceDim_foldl_spec d atVal ae.terms ⟨ae.offset, []⟩).1 c

theorem sliceDim_toAllocCoord {b : BufferVal} {d : Nat} (hd : d < b.dims.length) (atVal : Int) (c : Coord) :
    (b.sliceDim d atVal).toAllocCoord c = b.toAllocCoord (insertCoordAt d atVal c) := by
  unfold BufferVal.sliceDim BufferVal.toAllocCoord CoordMap.sliceDim CoordMap.eval
  simp only [hd, ↓reduceDIte, List.map_map]; exact List.map_congr_left fun ae _ => axisExpr_sliceDim_eval ae d atVal c

theorem coordMapInRange_sliceDim {b : BufferVal} (hr : CoordMapInRange b)
    {d : Nat} (hd : d < b.dims.length) (atVal : Int) : CoordMapInRange (b.sliceDim d atVal) := by
  unfold CoordMapInRange BufferVal.sliceDim BufferVal.rank
  simp only [hd, ↓reduceDIte, List.length_eraseIdx_of_lt hd, CoordMap.sliceDim, List.mem_map]
  rintro _ ⟨ae, hae, rfl⟩ p hp
  rcases (sliceDim_foldl_spec d atVal ae.terms ⟨ae.offset, []⟩).2 p hp with h | ⟨k, s, hm, hne, rfl⟩
  · cases h
  · have hk : k < b.dims.length := hr ae hae (k, s) hm; dsimp only; split <;> omega

theorem sliceDim_nonBroadcast {b : BufferVal} (hNb : NonBroadcast b) (d : Nat) (atVal : Int) :
    NonBroadcast (b.sliceDim d atVal) := by
  unfold BufferVal.sliceDim NonBroadcast; split; · exact fun dv hdv => hNb dv (List.mem_of_mem_eraseIdx hdv)
  · exact hNb

theorem sliceDim_backing_cases (b : BufferVal) (d : Nat) (atVal : Int) :
    (b.sliceDim d atVal).backing = b.backing ∨ (b.sliceDim d atVal).backing = .none := by
  unfold BufferVal.sliceDim; split; · dsimp only; split <;> [exact Or.inl rfl; exact Or.inr rfl]
  · exact Or.inl rfl

theorem sliceDim_containsCoord_iff {b : BufferVal} {d : Nat} (hd : d < b.dims.length) (atVal : Int) (c : Coord) :
    (b.sliceDim d atVal).ContainsCoord c ∧ (b.dims[d].Contains atVal) ↔ b.ContainsCoord (insertCoordAt d atVal c) := by
  simp only [BufferVal.sliceDim, BufferVal.ContainsCoord, hd, ↓reduceDIte]
  refine ⟨fun ⟨hc, hat⟩ i dv hi => ?_, fun hc => ⟨fun i dv hi => ?_, insertCoordAt_getD_eq d atVal c ▸ hc d b.dims[d] (List.getElem?_eq_getElem hd)⟩⟩
  · by_cases hlt : i < d
    · rw [insertCoordAt_getD_lt hlt]; exact hc i dv (by rwa [List.getElem?_eraseIdx_of_lt hlt])
    · by_cases heq : i = d
      · subst heq; rw [List.getElem?_eq_getElem hd, Option.some.injEq] at hi; subst hi; rwa [insertCoordAt_getD_eq]
      · rw [insertCoordAt_getD_gt (by omega)]
        exact hc (i - 1) dv (by rw [List.getElem?_eraseIdx_of_ge (by omega), show i - 1 + 1 = i by omega]; exact hi)
  · by_cases hlt : i < d
    · rw [List.getElem?_eraseIdx_of_lt hlt] at hi; exact insertCoordAt_getD_lt hlt atVal c ▸ hc i dv hi
    · rw [List.getElem?_eraseIdx_of_ge (by omega)] at hi
      exact (by simpa only [Nat.add_sub_cancel] using insertCoordAt_getD_gt (show d < i + 1 by omega) atVal c :
        (insertCoordAt d atVal c).getD (i + 1) 0 = c.getD i 0) ▸ hc (i + 1) dv hi

theorem sliceDim_backing_eq_iff {b : BufferVal} {d : Nat} (hd : d < b.dims.length) (atVal : Int) :
    (b.sliceDim d atVal).backing = (if b.dims[d].contains atVal then b.backing else .none) := by
  simp only [BufferVal.sliceDim, hd, ↓reduceDIte]

/-- Re-insert sliced coordinate values `vals` into an unsliced coordinate `cSlice`,
    the exact right-inverse of `dropSlicedCoords`. -/
def insertSlicedCoords : List (Option Int) → Coord → Coord
  | [], c => c
  | some v :: rest, c => v :: insertSlicedCoords rest c
  | none :: rest, [] => 0 :: insertSlicedCoords rest []
  | none :: rest, x :: xs => x :: insertSlicedCoords rest xs

theorem insertSlicedCoords_cons_none (rest : List (Option Int)) (c : Coord) :
    insertSlicedCoords (none :: rest) c = c.getD 0 0 :: insertSlicedCoords rest c.tail := by cases c <;> rfl

theorem insertSlicedCoords_getD_some : ∀ (vals : List (Option Int)) (c : Coord) (d : Nat) (v : Int),
    vals[d]? = some (some v) → (insertSlicedCoords vals c).getD d 0 = v
  | [], _, _, _, h | none :: _, _, 0, _, h => by cases h
  | some _ :: _, _, 0, _, h => by cases h; rfl
  | some _ :: rest, c, d + 1, v, h => insertSlicedCoords_getD_some rest c d v h
  | none :: rest, c, d + 1, v, h => by rw [insertSlicedCoords_cons_none]; exact insertSlicedCoords_getD_some rest c.tail d v h

theorem insertSlicedCoords_nil_eq (c : Coord) : insertSlicedCoords [] c = c := rfl

private theorem sliceBuffer_snoc (b : BufferVal) (init : List (Option Int)) (last : Option Int) :
    b.sliceBuffer (init ++ [last]) =
      (match last with | some v => b.sliceDim init.length v | none => b).sliceBuffer init := by
  have h : ((init ++ [last]).zipIdx).reverse = (last, init.length) :: (init.zipIdx).reverse := by
    rw [List.zipIdx_append, List.reverse_append]
    simp only [Nat.zero_add, List.zipIdx_cons, List.zipIdx_nil, List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append]
  cases last <;> simp only [BufferVal.sliceBuffer, h, List.foldl_cons]

private theorem insertSlicedCoords_snoc_some (xs : List (Option Int)) (v : Int) (c : Coord) :
    insertSlicedCoords (xs ++ [some v]) c = insertCoordAt xs.length v (insertSlicedCoords xs c) := by
  induction xs generalizing c with
  | nil => exact (insertCoordAt_zero v c).symm
  | cons a _ ih => cases a <;> simp only [List.cons_append, insertSlicedCoords, insertSlicedCoords_cons_none, List.length_cons, ih, insertCoordAt_succ]

private theorem insertSlicedCoords_snoc_none (xs : List (Option Int)) (c : Coord) (i : Nat) :
    (insertSlicedCoords (xs ++ [none]) c).getD i 0 = (insertSlicedCoords xs c).getD i 0 := by
  induction xs generalizing c i with
  | nil => cases c <;> cases i <;> rfl
  | cons a _ ih => cases a with
    | some _ => cases i <;> [rfl; exact ih c _]
    | none => simp only [List.cons_append, insertSlicedCoords_cons_none]; cases i <;> [rfl; exact ih c.tail _]

private theorem forall_snoc_some {xs : List (Option Int)} {last : Option Int} {P : Nat → Int → Prop} :
    (∀ d v, (xs ++ [last])[d]? = some (some v) → P d v) ↔
      (∀ d v, xs[d]? = some (some v) → P d v) ∧ (∀ v, last = some v → P xs.length v) := by
  refine ⟨fun h => ⟨fun d v hd => h d v (by rwa [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hd).1]),
      fun v hv => h xs.length v (by simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, hv])⟩,
    fun ⟨h1, h2⟩ d v hd => ?_⟩
  by_cases hlt : d < xs.length
  · exact h1 d v (by rwa [List.getElem?_append_left hlt] at hd)
  · rw [List.getElem?_append_right (by omega)] at hd
    rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hlt) with rfl | hgt
    · simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hd; exact h2 v hd
    · rw [List.getElem?_eq_none (show [last].length ≤ d - xs.length by simp only [List.length_singleton]; omega)] at hd; cases hd

private theorem if_bool_and_backing {p q r : Bool} (h : p = q) (b : BufBacking) :
    (if p = true then (if r = true then b else .none) else .none) = (if (q && r) = true then b else .none) := by
  subst h; cases p <;> cases r <;> rfl

/-- Exact bridge between `sliceBuffer` and `insertSlicedCoords`! -/
theorem sliceBuffer_props {b : BufferVal} {vals : List (Option Int)} (hLen : vals.length ≤ b.rank) :
    CoordMapInRange b →
    CoordMapInRange (b.sliceBuffer vals) ∧
    (NonBroadcast b → NonBroadcast (b.sliceBuffer vals)) ∧
    ((b.sliceBuffer vals).backing =
      if (vals.zipIdx).all (fun (v?, d) => match v? with | some v => (b.dim d).contains v | none => true)
      then b.backing else .none) ∧
    (∀ c : Coord, (b.sliceBuffer vals).toAllocCoord c = b.toAllocCoord (insertSlicedCoords vals c)) ∧
    (∀ c : Coord, ((b.sliceBuffer vals).ContainsCoord c ∧
      ∀ d v, vals[d]? = some (some v) → (b.dim d).Contains v) ↔ b.ContainsCoord (insertSlicedCoords vals c)) := by
  induction vals using list_snoc_rec generalizing b with
  | hnil => intro hcm; exact ⟨hcm, id, rfl, fun _ => rfl, fun _ => by simp only [BufferVal.sliceBuffer, List.zipIdx_nil, List.reverse_nil, List.foldl_nil, insertSlicedCoords, List.getElem?_nil, reduceCtorEq, false_implies, implies_true, and_true]⟩
  | hsnoc init last ih =>
    intro hcm
    have hLastLt : init.length < b.dims.length := by simp only [List.length_append, List.length_singleton] at hLen; unfold BufferVal.rank at hLen; omega
    rw [sliceBuffer_snoc]; cases last with
    | none =>
      dsimp only; obtain ⟨hCMf, hNBf, hBackf, hMapf, hContf⟩ := ih (by simp only [List.length_append, List.length_singleton] at hLen; omega) hcm
      refine ⟨hCMf, hNBf, by rw [hBackf, List.zipIdx_append, List.all_append]; simp only [List.zipIdx_cons, List.zipIdx_nil, List.all_cons, List.all_nil, Bool.and_true],
        fun c => (hMapf c).trans (toAllocCoord_congr hcm fun d _ => (insertSlicedCoords_snoc_none init c d).symm),
        fun c => by rw [ContainsCoord_congr b (fun d _ => insertSlicedCoords_snoc_none init c d), ← hContf c, forall_snoc_some]; simp only [reduceCtorEq, false_implies, implies_true, and_true]⟩
    | some v =>
      dsimp only; set b1 := b.sliceDim init.length v
      have hRank1 : init.length ≤ b1.rank := by simp only [b1, BufferVal.sliceDim, BufferVal.rank, hLastLt, ↓reduceDIte, List.length_eraseIdx_of_lt hLastLt]; omega
      obtain ⟨hCMf, hNBf, hBackf, hMapf, hContf⟩ := ih hRank1 (coordMapInRange_sliceDim hcm hLastLt v)
      have hDim1 : ∀ d < init.length, b1.dim d = b.dim d := fun d hd => by
        simp only [b1, BufferVal.sliceDim, BufferVal.dim, hLastLt, ↓reduceDIte, List.getD_eq_getElem?_getD, List.getElem?_eraseIdx_of_lt hd]
      refine ⟨hCMf, fun hnb => hNBf (sliceDim_nonBroadcast hnb _ v), ?_,
        fun c => by rw [hMapf c, sliceDim_toAllocCoord hLastLt v, insertSlicedCoords_snoc_some], fun c => ?_⟩
      · rw [hBackf, List.zipIdx_append, List.all_append, sliceDim_backing_eq_iff hLastLt v]
        simp only [List.zipIdx_cons, List.zipIdx_nil, Nat.zero_add, List.all_cons, List.all_nil, Bool.and_true, buf_dim_eq_getElem hLastLt]
        refine if_bool_and_backing (Bool.eq_iff_iff.mpr ?_) b.backing
        simp only [List.all_eq_true, Prod.forall, mem_zipIdx_iff]
        exact ⟨fun h x d hd => hDim1 d (List.getElem?_eq_some_iff.mp hd).1 ▸ h x d hd,
               fun h x d hd => (hDim1 d (List.getElem?_eq_some_iff.mp hd).1).symm ▸ h x d hd⟩
      · rw [insertSlicedCoords_snoc_some, ← sliceDim_containsCoord_iff hLastLt v, ← hContf c, forall_snoc_some]
        have hEqAll : (∀ d w, init[d]? = some (some w) → (b1.dim d).Contains w) ↔ (∀ d w, init[d]? = some (some w) → (b.dim d).Contains w) :=
          ⟨fun h d w hd => hDim1 d (List.getElem?_eq_some_iff.mp hd).1 ▸ h d w hd, fun h d w hd => (hDim1 d (List.getElem?_eq_some_iff.mp hd).1).symm ▸ h d w hd⟩
        simp only [hEqAll, Option.some.injEq, forall_eq', buf_dim_eq_getElem hLastLt, and_assoc]

private theorem sliceBuffer_rank {b : BufferVal} {vals : List (Option Int)} (hLen : vals.length ≤ b.rank) :
    (b.sliceBuffer vals).rank = b.rank - (vals.filter Option.isSome).length := by
  induction vals using list_snoc_rec generalizing b with
  | hnil => rfl
  | hsnoc init last ih =>
    have hLastLt : init.length < b.dims.length := by simp only [List.length_append, List.length_singleton] at hLen; unfold BufferVal.rank at hLen; omega
    rw [sliceBuffer_snoc]; cases last with
    | none =>
      dsimp only; rw [ih (by simp only [List.length_append, List.length_singleton] at hLen; omega)]
      simp only [List.filter_append, List.filter_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, List.filter_nil, List.append_nil]
    | some v =>
      dsimp only; have hRank1 : (b.sliceDim init.length v).rank = b.rank - 1 := by
        simp only [BufferVal.sliceDim, BufferVal.rank, hLastLt, ↓reduceDIte, List.length_eraseIdx_of_lt hLastLt]
      rw [ih (by rw [hRank1]; simp only [List.length_append, List.length_singleton] at hLen; omega), hRank1]
      simp only [List.filter_append, List.filter_cons, Option.isSome_some, ↓reduceIte, List.filter_nil, List.length_append, List.length_singleton]; omega

theorem injectiveStorage_sliceBuffer {b : BufferVal} {allocDims : List DimVal}
    {vals : List (Option Int)} (hLen : vals.length ≤ b.rank)
    (hCM : CoordMapInRange b) (hInj : InjectiveStorage b allocDims)
    (hSliceOk : ∀ d v, vals[d]? = some (some v) → (b.dim d).Contains v) :
    InjectiveStorage (b.sliceBuffer vals) allocDims := by
  obtain ⟨_, _, _, hMap, hCont⟩ := sliceBuffer_props hLen hCM
  have hInsInj : ∀ (vs : List (Option Int)) (c₁ c₂ : Coord) (r : Nat), vs.length ≤ r →
      (∀ d < r, (insertSlicedCoords vs c₁).getD d 0 = (insertSlicedCoords vs c₂).getD d 0) →
      ∀ k < r - (vs.filter Option.isSome).length, c₁.getD k 0 = c₂.getD k 0 := by
    intro vs; induction vs with
    | nil => exact fun _ _ _ _ hEq k hk => hEq k hk
    | cons a _ ih =>
      intro c₁ c₂ r hle hEq k hk; cases a with
      | some _ =>
        simp only [List.filter_cons, Option.isSome_some, ↓reduceIte, List.length_cons] at hk
        exact ih c₁ c₂ (r - 1) (by simp only [List.length_cons] at hle; omega) (fun d hd => hEq (d + 1) (by omega)) k (by omega)
      | none =>
        simp only [insertSlicedCoords_cons_none] at hEq; simp only [List.filter_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at hk
        cases k with
        | zero => exact hEq 0 (by simp only [List.length_cons] at hle; omega)
        | succ k' =>
          rw [← coord_tail_getD c₁, ← coord_tail_getD c₂]
          exact ih c₁.tail c₂.tail (r - 1) (by simp only [List.length_cons] at hle; omega) (fun d hd => hEq (d + 1) (by omega)) k' (by omega)
  intro c₁ c₂ h1 h2 hfold d hd; rw [hMap c₁, hMap c₂] at hfold
  exact hInsInj vals c₁ c₂ b.rank hLen (hInj _ _ ((hCont c₁).mp ⟨h1, hSliceOk⟩) ((hCont c₂).mp ⟨h2, hSliceOk⟩) hfold) d (sliceBuffer_rank hLen ▸ hd)

private theorem dropSlicedCoords_nil (xs : Coord) : dropSlicedCoords [] xs = xs := by
  suffices ∀ k, (xs.zipIdx k).filterMap (fun p => match ([] : List (Option Expr))[p.2]? with | some (some _) => none | _ => some p.1) = xs from this 0
  induction xs with | nil => intro _; rfl | cons _ _ ih => intro k; exact congrArg _ (ih (k + 1))

private theorem dropSlicedCoords_cons (s? : Option Expr) (srest : List (Option Expr)) (x : Int) (xs : Coord) :
    dropSlicedCoords (s? :: srest) (x :: xs) =
      match s? with | some _ => dropSlicedCoords srest xs | none => x :: dropSlicedCoords srest xs := by
  have hShift : ∀ (k : Nat) (ys : Coord),
      ((ys.zipIdx (k + 1)).filterMap fun p => match (s? :: srest)[p.2]? with | some (some _) => none | _ => some p.1) =
      ((ys.zipIdx k).filterMap fun p => match srest[p.2]? with | some (some _) => none | _ => some p.1) := by
    intro k ys; induction ys generalizing k with
    | nil => rfl
    | cons _ _ ih => simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]; rw [ih (k + 1)]
  unfold dropSlicedCoords; simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero]
  cases s? with | none => exact congrArg (x :: ·) (hShift 0 xs) | some _ => exact hShift 0 xs

/-- `dropSlicedCoords` cancels `insertSlicedCoords` on every unsliced coordinate index! -/
theorem dropSlicedCoords_insertSlicedCoords :
    ∀ (slices : List (Option Expr)) (vals : List (Option Int)) (c : Coord),
      slices.length = vals.length →
      (∀ d : Nat, (slices[d]?.bind id).isSome = (vals[d]?.bind id).isSome) →
      ∀ (k : Nat), (dropSlicedCoords slices (insertSlicedCoords vals c)).getD k 0 = c.getD k 0
  | [], [], _, _, _, _ => by rw [insertSlicedCoords, dropSlicedCoords_nil]
  | [], _ :: _, _, hlen, _, _ | _ :: _, [], _, hlen, _, _ => by cases hlen
  | s? :: srest, v? :: vrest, c, hlen, hshape, k => by
    have h0 := hshape 0; simp only [List.getElem?_cons_zero, Option.bind_some, id_eq] at h0
    have hRestL : srest.length = vrest.length := Nat.succ.inj hlen
    have hRestS : ∀ d, (srest[d]?.bind id).isSome = (vrest[d]?.bind id).isSome := fun d => hshape (d + 1)
    cases s? <;> cases v? <;> cases h0
    · rw [insertSlicedCoords_cons_none, dropSlicedCoords_cons]; cases k with
      | zero => rfl
      | succ k' => rw [← coord_tail_getD c]; exact dropSlicedCoords_insertSlicedCoords srest vrest c.tail hRestL hRestS k'
    · simp only [insertSlicedCoords, dropSlicedCoords_cons]
      exact dropSlicedCoords_insertSlicedCoords srest vrest c hRestL hRestS k

/-- Dual direction: for any `cFull` matching `vals` on sliced dims, `insertSlicedCoords vals (dropSlicedCoords slices cFull)`
    agrees with `cFull` on EVERY index! -/
theorem insertSlicedCoords_dropSlicedCoords_getD :
    ∀ (slices : List (Option Expr)) (vals : List (Option Int)) (cFull : Coord),
      slices.length = vals.length →
      (∀ d : Nat, (slices[d]?.bind id).isSome = (vals[d]?.bind id).isSome) →
      (∀ d v, vals[d]? = some (some v) → cFull.getD d 0 = v) →
      ∀ d : Nat, (insertSlicedCoords vals (dropSlicedCoords slices cFull)).getD d 0 = cFull.getD d 0
  | [], [], _, _, _, _, _ => by rw [dropSlicedCoords_nil, insertSlicedCoords]
  | [], _ :: _, _, hlen, _, _, _ | _ :: _, [], _, hlen, _, _, _ => by cases hlen
  | s? :: srest, v? :: vrest, cFull, hlen, hshape, hmatch, d => by
    have h0 := hshape 0; simp only [List.getElem?_cons_zero, Option.bind_some, id_eq] at h0
    have hRestL : srest.length = vrest.length := Nat.succ.inj hlen
    have hRestS : ∀ i, (srest[i]?.bind id).isSome = (vrest[i]?.bind id).isSome := fun i => hshape (i + 1)
    have hRestM : ∀ i w, vrest[i]? = some (some w) → cFull.tail.getD i 0 = w := fun i w hi => by rw [coord_tail_getD]; exact hmatch (i + 1) w hi
    cases s? <;> cases v? <;> cases h0
    · have hIns : insertSlicedCoords (none :: vrest) (dropSlicedCoords (none :: srest) cFull) =
          cFull.getD 0 0 :: insertSlicedCoords vrest (dropSlicedCoords srest cFull.tail) := by
        cases cFull with | nil => rfl | cons x xs => rw [dropSlicedCoords_cons]; rfl
      rw [hIns]; cases d with
      | zero => rfl
      | succ d' => rw [← coord_tail_getD cFull]; exact insertSlicedCoords_dropSlicedCoords_getD srest vrest cFull.tail hRestL hRestS hRestM d'
    · rename_i e v
      have hDrop : dropSlicedCoords (some e :: srest) cFull = dropSlicedCoords srest cFull.tail := by
        cases cFull with | nil => rfl | cons x xs => exact dropSlicedCoords_cons _ _ x xs
      rw [hDrop]; cases d with
      | zero => exact (hmatch 0 v rfl).symm
      | succ d' => rw [← coord_tail_getD cFull]; exact insertSlicedCoords_dropSlicedCoords_getD srest vrest cFull.tail hRestL hRestS hRestM d'

end Slinky.Builder
