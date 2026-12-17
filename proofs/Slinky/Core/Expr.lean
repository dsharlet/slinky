/-
Symbolic expressions, intervals, boxes, and buffer dimension expressions.
Full 1-to-1 C++ AST parity with `slinky/runtime/expr.h`:
all 19 defined `expr_node_type` variants and all 13 `intrinsic` operations.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer

@[expose] public section

namespace Slinky

/-- Buffer metadata field accessed by a `variable` expression (`slinky::buffer_field`). -/
inductive BufferField where
  | rank
  | elemSize
  | min (dim : Nat)
  | max (dim : Nat)
  | stride (dim : Nat)
  | foldFactor (dim : Nat)
  deriving DecidableEq, Repr

/-- Binary arithmetic, comparison, and logical operators (`DECLARE_BINARY_OP` in `expr.h`). -/
inductive BinOp where
  | add
  | sub
  | mul
  | div
  | mod
  | min
  | max
  | eq
  | ne
  | lt
  | le
  | and
  | or
  deriving DecidableEq, Repr

/-- All 13 Slinky intrinsic operations (`slinky::intrinsic`, excluding `none` which is `Expr.call`). -/
inductive Intrinsic where
  | abs
  | andThen
  | orElse
  | bufferAt
  | bufferSizeBytes
  | semaphoreInit
  | semaphoreSignal
  | semaphoreWait
  | waitFor
  | traceBegin
  | traceEnd
  | free
  | validateBuffer
  deriving DecidableEq, Repr

/-- Slinky symbolic expressions (`slinky::expr`, defined nodes).
    Undefined `expr()` in optional slots is modeled explicitly as `Option Expr`. -/
inductive Expr where
  | var       (sym : Var)
  | bufField  (sym : Var) (field : BufferField)
  | const     (val : Int)
  | constBuf  (buf : ConstBuffer)
  | letE      (lets : List (Var × Expr)) (body : Expr)
  | binOp     (op : BinOp) (a b : Expr)
  | not       (a : Expr)
  | select    (cond t f : Expr)
  | intrinsic (fn : Intrinsic) (args : List (Option Expr))
  | call      (fnId : ExprFnId) (args : List Expr)
  deriving Repr

instance : Inhabited Expr := ⟨.const 0⟩

/-- Symbolic closed interval `[min, max]` (`slinky::interval_expr`).
    `none` denotes an unbounded endpoint (`-∞` for `min`, `+∞` for `max`). -/
structure IntervalExpr where
  min : Option Expr := none
  max : Option Expr := none
  deriving Repr, Inhabited

/-- Symbolic multidimensional box (`slinky::box_expr`). -/
abbrev BoxExpr := List IntervalExpr

/-- Symbolic buffer dimension descriptor (`slinky::dim_expr`). -/
structure DimExpr where
  bounds     : IntervalExpr := {}
  stride     : Option Expr := none
  foldFactor : Option Expr := none
  deriving Repr, Inhabited

namespace Expr

def add (a b : Expr) : Expr := .binOp .add a b
def sub (a b : Expr) : Expr := .binOp .sub a b
def mul (a b : Expr) : Expr := .binOp .mul a b
def div (a b : Expr) : Expr := .binOp .div a b
def mod (a b : Expr) : Expr := .binOp .mod a b
def min (a b : Expr) : Expr := .binOp .min a b
def max (a b : Expr) : Expr := .binOp .max a b
def eq  (a b : Expr) : Expr := .binOp .eq a b
def ne  (a b : Expr) : Expr := .binOp .ne a b
def lt  (a b : Expr) : Expr := .binOp .lt a b
def le  (a b : Expr) : Expr := .binOp .le a b
def gt  (a b : Expr) : Expr := .binOp .lt b a
def ge  (a b : Expr) : Expr := .binOp .le b a
def and (a b : Expr) : Expr := .binOp .and a b
def or  (a b : Expr) : Expr := .binOp .or a b

def andThen (args : List Expr) : Expr := .intrinsic .andThen (args.map some)
def orElse (args : List Expr) : Expr := .intrinsic .orElse (args.map some)
def abs (x : Expr) : Expr := .intrinsic .abs [some x]

def bufRank (b : Var) : Expr := .bufField b .rank
def bufElemSize (b : Var) : Expr := .bufField b .elemSize
def bufMin (b : Var) (d : Nat) : Expr := .bufField b (.min d)
def bufMax (b : Var) (d : Nat) : Expr := .bufField b (.max d)
def bufStride (b : Var) (d : Nat) : Expr := .bufField b (.stride d)
def bufFoldFactor (b : Var) (d : Nat) : Expr := .bufField b (.foldFactor d)
def bufExtent (b : Var) (d : Nat) : Expr := add (sub (bufMax b d) (bufMin b d)) (.const 1)

def bufferAt (buf : Var) (coords : List (Option Expr)) : Expr :=
  .intrinsic .bufferAt (some (.var buf) :: coords)

def bufferSizeBytes (buf : Var) : Expr :=
  .intrinsic .bufferSizeBytes [some (.var buf)]

def validateBuffer (buf : Var) : Expr :=
  .intrinsic .validateBuffer [some (.var buf)]

def freeBuf (buf : Var) : Expr :=
  .intrinsic .free [some (.var buf)]

def semaphoreInit (sem : Expr) (count : Option Expr := none) : Expr :=
  .intrinsic .semaphoreInit [some sem, count]

def semaphoreSignal (pairs : List (Expr × Option Expr)) : Expr :=
  .intrinsic .semaphoreSignal (pairs.flatMap fun (s, c) => [some s, c])

def semaphoreWait (pairs : List (Expr × Option Expr)) : Expr :=
  .intrinsic .semaphoreWait (pairs.flatMap fun (s, c) => [some s, c])

def waitFor (tasks : List Var) : Expr :=
  .intrinsic .waitFor (tasks.map fun t => some (.var t))

def traceBegin (namePtr : Expr) : Expr :=
  .intrinsic .traceBegin [some namePtr]

def traceEnd (token : Expr) : Expr :=
  .intrinsic .traceEnd [some token]

/-- Whether an expression is purely a constant (`constant` or `constant_buffer`). -/
def isConstantNode : Expr → Bool
  | .const _ | .constBuf _ => true
  | _ => false

end Expr

namespace IntervalExpr

def all : IntervalExpr := ⟨none, none⟩

def point (x : Expr) : IntervalExpr := ⟨some x, some x⟩

def bounds (lo hi : Expr) : IntervalExpr := ⟨some lo, some hi⟩

def range (lo hi : Expr) : IntervalExpr := ⟨some lo, some (.sub hi (.const 1))⟩

def minExtent (lo ext : Expr) : IntervalExpr := ⟨some lo, some (.sub (.add lo ext) (.const 1))⟩

def bufBounds (b : Var) (d : Nat) : IntervalExpr :=
  ⟨some (.bufMin b d), some (.bufMax b d)⟩

def union (a b : IntervalExpr) : IntervalExpr :=
  let lo := match a.min, b.min with
    | some x, some y => some (.min x y)
    | _, _ => none
  let hi := match a.max, b.max with
    | some x, some y => some (.max x y)
    | _, _ => none
  ⟨lo, hi⟩

def intersect (a b : IntervalExpr) : IntervalExpr :=
  let lo := match a.min, b.min with
    | some x, some y => some (.max x y)
    | some x, none => some x
    | none, some y => some y
    | none, none => none
  let hi := match a.max, b.max with
    | some x, some y => some (.min x y)
    | some x, none => some x
    | none, some y => some y
    | none, none => none
  ⟨lo, hi⟩

end IntervalExpr

namespace DimExpr

/-- Default symbolic `dim_expr` created by `buffer_expr::make` for dimension `d`. -/
def ofBuffer (b : Var) (d : Nat) : DimExpr :=
  { bounds := IntervalExpr.bufBounds b d
    stride := some (.bufStride b d)
    foldFactor := some (.bufFoldFactor b d) }

def isBroadcastExpr (d : DimExpr) : Option Expr :=
  match d.bounds.min, d.bounds.max, d.stride with
  | some lo, some hi, some st =>
    some (.and (.and (.eq lo (.const 0)) (.eq hi (.const 0))) (.eq st (.const 0)))
  | _, _, _ => none

end DimExpr

end Slinky
