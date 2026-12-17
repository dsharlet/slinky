/-
Core identifier and primitive value types for the Slinky formalization.
Mirrors `slinky::var` (`slinky/runtime/expr.h`) and strongly types internal handles.
-/

module

@[expose] public section

namespace Slinky

/-- Symbolic variable identifier (mirrors `slinky::var`).
    Optional/invalid C++ `var()` is modeled as `Option Var`. -/
structure Var where
  id : Nat
  deriving DecidableEq, Repr, Hashable, Ord, Inhabited

instance : LT Var where
  lt a b := a.id < b.id

instance : LE Var where
  le a b := a.id ≤ b.id

instance (a b : Var) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.id < b.id))

instance (a b : Var) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.id ≤ b.id))

/-- Unique identifier for a `Func` node in the Input IR graph. -/
structure FuncId where
  id : Nat
  deriving DecidableEq, Repr, Hashable, Ord, Inhabited

/-- Identifier for an opaque `call_stmt` / `func` callback target. -/
structure OpId where
  id : Nat
  deriving DecidableEq, Repr, Hashable, Ord, Inhabited

/-- Identifier for a custom `copy_stmt` implementation (must be equivalent to `slinky::copy`). -/
structure CopyOpId where
  id : Nat
  deriving DecidableEq, Repr, Hashable, Ord, Inhabited

/-- Identifier for a user-defined pure expression callback (`call` with `intrinsic::none`). -/
structure ExprFnId where
  id : Nat
  deriving DecidableEq, Repr, Hashable, Ord, Inhabited

/-- Unique heap allocation handle in the logical coordinate-space memory model. -/
structure AllocId where
  id : Nat
  deriving DecidableEq, Repr, Hashable, Ord, Inhabited

/-- Unique concurrent task handle created by `async` or parallel `loop`. -/
structure TaskId where
  id : Nat
  deriving DecidableEq, Repr, Hashable, Ord, Inhabited

/-- Multi-dimensional integer coordinate.
    Trailing coordinates beyond a buffer's rank are implicitly broadcast. -/
abbrev Coord := List Int

/-- Abstract buffer element value.
    Modeled as `Int` so scalars, constant buffers, semaphores, and `#eval` tests compose seamlessly. -/
abbrev Val := Int

end Slinky
