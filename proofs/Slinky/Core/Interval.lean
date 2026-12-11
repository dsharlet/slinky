/-
Concrete integer intervals and multidimensional boxes.
Mirrors concrete evaluated `interval` (`slinky/runtime/evaluate.cc`) and `box` domains.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic

@[expose] public section

namespace Slinky

/-- Closed integer interval `[min, max]`. Empty when `max < min`. -/
structure Interval where
  min : Int
  max : Int
  deriving DecidableEq, Repr, Inhabited

namespace Interval

/-- Single-point interval `[x, x]`. -/
def point (x : Int) : Interval := ⟨x, x⟩

/-- Half-open range `[begin, end)` represented as closed `[begin, end - 1]`. -/
def range (begin end_ : Int) : Interval := ⟨begin, end_ - 1⟩

/-- Interval `[min, min + extent)`. -/
def minExtent (min extent : Int) : Interval := ⟨min, min + extent - 1⟩

/-- Canonical empty interval `[1, 0]`. -/
def emptyVal : Interval := ⟨1, 0⟩

def isEmpty (iv : Interval) : Bool :=
  iv.max < iv.min

def extent (iv : Interval) : Int :=
  if iv.min ≤ iv.max then iv.max - iv.min + 1 else 0

def contains (iv : Interval) (x : Int) : Bool :=
  iv.min ≤ x && x ≤ iv.max

def Contains (iv : Interval) (x : Int) : Prop :=
  iv.min ≤ x ∧ x ≤ iv.max

def Subset (a b : Interval) : Prop :=
  ∀ x, a.Contains x → b.Contains x

/-- Intersection of two intervals: `[max a.min b.min, min a.max b.max]`. -/
def intersect (a b : Interval) : Interval :=
  ⟨Max.max a.min b.min, Min.min a.max b.max⟩

/-- Hull union of two intervals: `[min a.min b.min, max a.max b.max]`
    (matches `interval_expr::operator|`). -/
def union (a b : Interval) : Interval :=
  ⟨Min.min a.min b.min, Max.max a.max b.max⟩

/-- Enumerate all integer coordinates in `[iv.min, iv.max]` in ascending order. -/
def elements (iv : Interval) : List Int :=
  if iv.min ≤ iv.max then
    let n : Nat := (iv.max - iv.min + 1).toNat
    (List.range n).map (fun (i : Nat) => iv.min + (i : Int))
  else
    []

theorem contains_iff (iv : Interval) (x : Int) :
    iv.contains x = true ↔ iv.Contains x := by
  simp [contains, Contains, Bool.and_eq_true, decide_eq_true_eq]

theorem mem_elements_iff (iv : Interval) (x : Int) :
    x ∈ iv.elements ↔ iv.Contains x := by
  unfold elements Contains
  split
  · rename_i h
    simp only [List.mem_map, List.mem_range]
    constructor
    · rintro ⟨i, hi, rfl⟩
      omega
    · rintro ⟨h1, h2⟩
      refine ⟨(x - iv.min).toNat, ?_, ?_⟩ <;> omega
  · rename_i h
    simp only [List.not_mem_nil, false_iff]
    omega

theorem intersect_contains_iff (a b : Interval) (x : Int) :
    (a.intersect b).Contains x ↔ a.Contains x ∧ b.Contains x := by
  simp [intersect, Contains]
  omega

theorem intersect_assoc (a b c : Interval) :
    (a.intersect b).intersect c = a.intersect (b.intersect c) := by
  cases a; cases b; cases c
  simp only [intersect, Interval.mk.injEq]
  constructor <;> omega

theorem union_contains_left (a b : Interval) {x : Int} (hx : a.Contains x) :
    (a.union b).Contains x := by
  simp only [union, Contains] at *
  omega

theorem union_contains_right (a b : Interval) {x : Int} (hx : b.Contains x) :
    (a.union b).Contains x := by
  simp only [union, Contains] at *
  omega

theorem extent_nonneg (iv : Interval) : 0 ≤ iv.extent := by
  unfold extent
  split <;> omega

theorem isEmpty_iff (iv : Interval) :
    iv.isEmpty = true ↔ ∀ x, ¬ iv.Contains x := by
  simp only [isEmpty, Contains, decide_eq_true_eq]
  constructor
  · intro h x ⟨h1, h2⟩; omega
  · intro h
    by_contra hge
    exact h iv.min ⟨by omega, by omega⟩

end Interval

/-- A concrete multidimensional box. -/
abbrev Box := List Interval

namespace Box

/-- Whether coordinate `c` lies inside `box` (dimensions beyond `box.length` are unconstrained). -/
def containsCoord (box : Box) (c : Coord) : Bool :=
  (box.zipIdx).all fun (iv, d) => iv.contains (c.getD d 0)

def ContainsCoord (box : Box) (c : Coord) : Prop :=
  ∀ (d : Nat) (iv : Interval), box[d]? = some iv → iv.Contains (c.getD d 0)

/-- Cartesian product of all integer coordinates in `box`. -/
def allCoords : Box → List Coord
  | [] => [[]]
  | iv :: rest =>
    let restCoords := allCoords rest
    iv.elements.flatMap fun x => restCoords.map (fun xs => x :: xs)

theorem mem_allCoords_iff : ∀ (box : Box) (c : Coord),
    c ∈ allCoords box ↔ c.length = box.length ∧ box.ContainsCoord c := by
  intro box
  induction box with
  | nil =>
    intro c
    simp only [allCoords, List.mem_singleton, List.length_nil, ContainsCoord,
      List.getElem?_nil, reduceCtorEq, false_implies, implies_true, and_true]
    exact List.eq_nil_iff_length_eq_zero
  | cons iv rest ih =>
    intro c
    simp only [allCoords, List.mem_flatMap, List.mem_map]
    constructor
    · rintro ⟨x, hx, xs, hxs, rfl⟩
      rw [Interval.mem_elements_iff] at hx
      rw [ih] at hxs
      refine ⟨by simp [hxs.1], ?_⟩
      intro d iv' hd
      cases d with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hd
        subst hd
        simpa using hx
      | succ d' =>
        simp only [List.getElem?_cons_succ] at hd
        simpa using hxs.2 d' iv' hd
    · rintro ⟨hlen, hcont⟩
      cases c with
      | nil => simp at hlen
      | cons x xs =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
        refine ⟨x, ?_, xs, ?_, rfl⟩
        · rw [Interval.mem_elements_iff]
          have h0 := hcont 0 iv (by simp)
          simpa using h0
        · rw [ih]
          refine ⟨hlen, ?_⟩
          intro d' iv' hd'
          have hs := hcont (d' + 1) iv' (by simpa using hd')
          simpa using hs

end Box

end Slinky
