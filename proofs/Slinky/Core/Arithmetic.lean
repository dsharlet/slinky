/-
Mathematical integer arithmetic matching `slinky/base/arithmetic.h`.
Uses unbounded mathematical `Int` with Slinky's Euclidean division/modulo conventions
(including `a / 0 = 0` and `a % 0 = 0`).
-/

module

public import Mathlib.Tactic.ByContra
public import Mathlib.Tactic.Linarith

@[expose] public section

namespace Slinky

/-- Slinky's Euclidean integer division (`slinky::euclidean_div`), defining division by 0 as 0.
    Note: Lean's `Int` `/` is Euclidean division `Int.ediv` (already 0 at `b = 0`). -/
def slinkyDiv (a b : Int) : Int :=
  if b == 0 then 0 else a / b

/-- Slinky's Euclidean integer modulo (`slinky::euclidean_mod`), defining modulo 0 as 0.
    Note: Lean's `Int` `%` is Euclidean modulo `Int.emod` with `a % 0 = a`,
    whereas Slinky explicitly defines `euclidean_mod(a, 0) = 0`. -/
def slinkyMod (a b : Int) : Int :=
  if b == 0 then 0 else a % b

/-- Floor division (alias of `slinkyDiv`, matching `slinky::floor_div`). -/
def floorDiv (a b : Int) : Int :=
  slinkyDiv a b

/-- Ceiling division (`slinky::ceil_div`). -/
def ceilDiv (a b : Int) : Int :=
  floorDiv (a + b - 1) b

/-- Round `x` up to the next multiple of `n` (`slinky::align_up`). -/
def alignUp (x n : Int) : Int :=
  ceilDiv x n * n

/-- Round `x` down to the previous multiple of `n` (`slinky::align_down`). -/
def alignDown (x n : Int) : Int :=
  floorDiv x n * n

/-- Slinky truthiness (`x != 0`). -/
def toBool (x : Int) : Bool :=
  x != 0

/-- Slinky canonical boolean integer (`true ↦ 1`, `false ↦ 0`, matching `slinky::boolean`). -/
def ofBool (b : Bool) : Int :=
  if b then 1 else 0

@[simp]
theorem slinkyDiv_zero (a : Int) : slinkyDiv a 0 = 0 := by
  simp [slinkyDiv]

@[simp]
theorem slinkyMod_zero (a : Int) : slinkyMod a 0 = 0 := by
  simp [slinkyMod]

@[simp]
theorem zero_slinkyDiv (b : Int) : slinkyDiv 0 b = 0 := by
  unfold slinkyDiv
  split <;> simp

@[simp]
theorem zero_slinkyMod (b : Int) : slinkyMod 0 b = 0 := by
  unfold slinkyMod
  split <;> simp

@[simp]
theorem slinkyDiv_one (a : Int) : slinkyDiv a 1 = a := by
  simp [slinkyDiv]

@[simp]
theorem slinkyMod_one (a : Int) : slinkyMod a 1 = 0 := by
  simp [slinkyMod]

@[simp]
theorem slinkyMod_neg_one (a : Int) : slinkyMod a (-1) = 0 := by
  simp [slinkyMod]

theorem slinkyDiv_eq_ediv (a : Int) {b : Int} (hb : b ≠ 0) : slinkyDiv a b = a / b := by
  simp [slinkyDiv, hb]

theorem slinkyMod_eq_emod (a : Int) {b : Int} (hb : b ≠ 0) : slinkyMod a b = a % b := by
  simp [slinkyMod, hb]

theorem slinkyDiv_add_slinkyMod (a : Int) {b : Int} (hb : b ≠ 0) :
    b * slinkyDiv a b + slinkyMod a b = a := by
  rw [slinkyDiv_eq_ediv a hb, slinkyMod_eq_emod a hb]
  exact Int.mul_ediv_add_emod a b

theorem slinkyMod_nonneg (a : Int) {b : Int} (hb : b ≠ 0) : 0 ≤ slinkyMod a b := by
  rw [slinkyMod_eq_emod a hb]
  exact Int.emod_nonneg a hb

theorem slinkyMod_lt (a : Int) {b : Int} (hb : 0 < b) : slinkyMod a b < b := by
  have hne : b ≠ 0 := by omega
  rw [slinkyMod_eq_emod a hne]
  exact Int.emod_lt_of_pos a hb

theorem slinkyMod_add_mul (a k : Int) {b : Int} (hb : b ≠ 0) :
    slinkyMod (a + k * b) b = slinkyMod a b := by
  rw [slinkyMod_eq_emod _ hb, slinkyMod_eq_emod _ hb]
  rw [Int.mul_comm k b]
  exact Int.add_mul_emod_self_left a b k

/-- Two coordinates within `< b` of each other cannot collide under `slinkyMod _ b`.
    Core injectivity lemma for folded ring-buffer storage (`fold_factor = b`). -/
theorem eq_of_slinkyMod_eq_of_dist_lt {x y b : Int} (hb : 0 < b)
    (hxy₁ : x - y < b) (hxy₂ : y - x < b) (hmod : slinkyMod x b = slinkyMod y b) :
    x = y := by
  have hne : b ≠ 0 := by omega
  have hx := slinkyDiv_add_slinkyMod x hne
  have hy := slinkyDiv_add_slinkyMod y hne
  have hq : b * (slinkyDiv x b - slinkyDiv y b) = x - y := by
    rw [Int.mul_sub]
    omega
  have hdiff_lt : slinkyDiv x b - slinkyDiv y b < 1 := by
    by_contra h
    have hge : 1 ≤ slinkyDiv x b - slinkyDiv y b := by omega
    have : b * 1 ≤ b * (slinkyDiv x b - slinkyDiv y b) :=
      Int.mul_le_mul_of_nonneg_left hge (by omega)
    omega
  have hdiff_gt : -1 < slinkyDiv x b - slinkyDiv y b := by
    by_contra h
    have hle : slinkyDiv x b - slinkyDiv y b ≤ -1 := by omega
    have : b * (slinkyDiv x b - slinkyDiv y b) ≤ b * (-1) :=
      Int.mul_le_mul_of_nonneg_left hle (by omega)
    omega
  have hsub : slinkyDiv x b - slinkyDiv y b = 0 := by omega
  rw [hsub, Int.mul_zero] at hq
  omega

@[simp]
theorem toBool_ofBool (b : Bool) : toBool (ofBool b) = b := by
  cases b <;> rfl

end Slinky
