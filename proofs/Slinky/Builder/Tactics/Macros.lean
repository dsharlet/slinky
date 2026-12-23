/-
Lightweight domain proof macros for `Slinky.Builder`.
-/

module

public import Aesop
public import Slinky.Builder.Tactics.Attrs
public import Slinky.Builder.Tactics.Simp

@[expose] public section

namespace Slinky.Builder

/-- Discharge routine expression/box safety, freshness, and scope/ancestor side conditions. -/
macro "slinky_safe" : tactic =>
  `(tactic| (
    try simp only [slinky_safe]
    try first | done | omega | grind | aesop (rule_sets := [SlinkySafe])))

/-- Discharge environment and heap framing side conditions (`Env.set`, `Heap.SameOutside`). -/
macro "slinky_frame" : tactic =>
  `(tactic| (
    try simp only [slinky_frame]
    try first | done | grind | omega))

/-- Discharge linear/interval arithmetic side conditions with domain rewrites. -/
macro "slinky_bounds" : tactic =>
  `(tactic| (
    try simp only [slinky_arith]
    first | omega | grind))

/-- Discharge `Var` / `AllocId` / `FuncId` inequality/disjointness goals via `.id` arithmetic. -/
macro "var_omega" : tactic =>
  `(tactic| (
    simp only [var_eq_iff, var_ne_iff, allocId_eq_iff, funcId_eq_iff] at *
    omega))

/-- Simplify common `Bool`/`Decidable`/`BEq` combinations in the goal or hypotheses. -/
macro "simp_bool" loc:(Lean.Parser.Tactic.location)? : tactic =>
  `(tactic| simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
      Bool.and_eq_false_iff, Bool.or_eq_false_iff,
      decide_eq_true_eq, beq_iff_eq, beq_eq_false_iff_ne, bne_iff_ne] $[$loc]?)

/-- Peel nested `Except`/`Option` monadic `bind`/`map`/`pure` chains in the goal or hypotheses. -/
macro "peel_monad" loc:(Lean.Parser.Tactic.location)? : tactic =>
  `(tactic| simp only [slinky_inv, pure, Except.pure,
      Except.ok.injEq, Option.some.injEq, Prod.mk.injEq] $[$loc]?)

/-- Case-split an `Except` expression inside a hypothesis `h`, closing the `.error` branch
    and binding/destructing the `.ok` value with `pat` and equation `hx`. -/
macro "split_ok " h:ident " : " e:term " => " pat:rcasesPat ", " hx:ident : tactic =>
  `(tactic| (
    obtain ⟨val__, $hx:ident⟩ : ∃ val__, $e = Except.ok val__ := by
      cases hSplit__ : $e with
      | error _ => simp [hSplit__, bind, Except.bind, Except.map, Functor.map] at $h:ident
      | ok v__ => exact ⟨v__, rfl⟩
    rcases val__ with $pat
    simp only [$hx:term, bind, Except.bind, Except.map, Functor.map] at $h:ident))

/-- Case-split an `Option` expression inside a hypothesis `h`, closing the `none` branch
    and binding/destructing the `some` value with `pat` and equation `hx`. -/
macro "split_some " h:ident " : " e:term " => " pat:rcasesPat ", " hx:ident : tactic =>
  `(tactic| (
    obtain ⟨val__, $hx:ident⟩ : ∃ val__, $e = Option.some val__ := by
      cases hSplit__ : $e with
      | none => simp [hSplit__, bind, Option.bind, Option.map, Functor.map] at $h:ident
      | some v__ => exact ⟨v__, rfl⟩
    rcases val__ with $pat
    simp only [$hx:term, bind, Option.bind, Option.map, Functor.map] at $h:ident))

end Slinky.Builder
