/-
Imperative Output IR: statements (`Stmt`) and compiled pipelines (`Pipeline`).
Full 1-to-1 C++ AST parity with `slinky/runtime/stmt.h` and `slinky/runtime/pipeline.h`:
all 15 `stmt_node_type` variants plus `nop` (`stmt_node_type::none`).
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Input.IR

@[expose] public section

namespace Slinky

/-- Slinky imperative statement IR (`slinky::stmt` / `stmt_node_type` in `stmt.h`). -/
inductive Stmt where
  /-- Empty / undefined statement (`stmt_node_type::none`). -/
  | nop
  /-- Invoke a user callback (`call_stmt`). -/
  | callStmt
      (opId    : OpId)
      (inputs  : List Var)
      (outputs : List Var)
      (scalars : List Expr := [])
      (attrs   : CallAttrs := {})
  /-- Abstract copy/pad statement before `implement_copies` (`copy_stmt`). -/
  | copyStmt
      (copyOpId : Option CopyOpId := none)
      (src      : Var)
      (srcX     : List Expr)
      (dst      : Var)
      (dstX     : List Var)
      (pad      : Option Var := none)
  /-- Sequential variable bindings (`let_stmt`), with optional closure/constant metadata. -/
  | letStmt
      (lets        : List (Var × Expr))
      (body        : Stmt)
      (isClosure   : Bool := false)
      (isConstant  : Bool := false)
      (maxSymbolId : Option Nat := none)
  /-- Sequential block of statements (`block`). -/
  | block (stmts : List Stmt)
  /-- Serial (`maxWorkers ≤ 1`) or parallel (`maxWorkers > 1`) loop (`loop`). -/
  | loop
      (sym        : Var)
      (maxWorkers : Expr)
      (bounds     : IntervalExpr)
      (step       : Option Expr := some (.const 1))
      (body       : Stmt)
  /-- Allocate backing storage for `sym`, execute `body`, and free on exit (`allocate`). -/
  | allocate
      (sym      : Var)
      (storage  : MemoryType)
      (elemSize : Expr)
      (dims     : List DimExpr)
      (body     : Stmt)
  /-- Construct a `raw_buffer` descriptor around `base` (or metadata-only when `base = none`)
      (`make_buffer`). -/
  | makeBuffer
      (sym      : Var)
      (base     : Option Expr)
      (elemSize : Option Expr)
      (dims     : List DimExpr)
      (body     : Stmt)
  /-- Clone an existing buffer descriptor, sharing backing memory (`clone_buffer`). -/
  | cloneBuffer (sym : Var) (src : Var) (body : Stmt)
  /-- Create a multi-dimensional cropped view (`crop_buffer`). -/
  | cropBuffer (sym : Var) (src : Var) (bounds : List IntervalExpr) (body : Stmt)
  /-- Create a single-dimension cropped view (`crop_dim`). -/
  | cropDim (sym : Var) (src : Var) (dim : Nat) (bounds : IntervalExpr) (body : Stmt)
  /-- Create a multi-dimensional sliced view (`slice_buffer`). -/
  | sliceBuffer (sym : Var) (src : Var) (atCoords : List (Option Expr)) (body : Stmt)
  /-- Create a single-dimension sliced view (`slice_dim`). -/
  | sliceDim (sym : Var) (src : Var) (dim : Nat) (atCoord : Expr) (body : Stmt)
  /-- Permute / select dimensions (`transpose`). `none` entries denote `transpose::new_dim`. -/
  | transpose (sym : Var) (src : Var) (dims : List (Option Nat)) (body : Stmt)
  /-- Spawn `task` asynchronously (optional handle `sym`), run `body`, then join `task` (`async`). -/
  | async (sym : Option Var) (task : Stmt) (body : Stmt)
  /-- Runtime assertion (`check`); returns non-zero status code if `condition` is false. -/
  | check (condition : Expr)
  deriving Repr

instance : Inhabited Stmt := ⟨.nop⟩

namespace Stmt

def loopSerial : Expr := .const 1

def loopParallel : Expr := .const 2147483647

/-- Smart constructor flattening nested blocks and dropping `nop`, matching `block::make`. -/
def mkBlock (stmts : List Stmt) : Stmt :=
  let flat := stmts.flatMap fun s =>
    match s with
    | .nop => []
    | .block xs => xs
    | other => [other]
  match flat with
  | [] => .nop
  | [s] => s
  | xs => .block xs

def mkLet (sym : Var) (val : Expr) (body : Stmt) : Stmt :=
  .letStmt [(sym, val)] body false val.isConstantNode none

end Stmt

/-- Compiled pipeline object (`slinky::pipeline` in `slinky/runtime/pipeline.h`). -/
structure Pipeline where
  args    : List Var := []
  inputs  : List Var
  outputs : List Var
  body    : Stmt
  deriving Repr, Inhabited

end Slinky
