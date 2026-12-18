/-
Versioned JSON codecs (`ToJson` / `FromJson`) for the C++ ↔ Lean differential testing bridge.

Serializes and deserializes:
- Core types (`Var`, `DimVal`, `ConstBuffer`, `Expr`, `IntervalExpr`, `DimExpr`)
- Functional Input IR (`BufferExpr`, `CallAttrs`, `FuncInput`, `FuncOutput`, `Func`, `LoopNest`,
  `BuildOptions`, `PipelineSpec`)
- Imperative Output IR (`Stmt`, `Pipeline`)
- Concrete runtime buffers (`ConcreteBuf`) and full differential test cases (`DiffCase`, `OracleResult`)

Uses Lean 4's built-in `Lean.Data.Json` (zero external dependencies).
-/

module

public import Lean.Data.Json
public import Slinky.Core.Expr
public import Slinky.Input.IR
public import Slinky.Output.IR
public import Slinky.Interop.OpCatalog

@[expose] public section

namespace Slinky.Interop

open Lean
open Slinky

/-! ### 1. Wire-Format Helpers -/

def getOptField? {α : Type} [FromJson α] (j : Json) (k : String) : Except String (Option α) :=
  match j.getObjVal? k with
  | .error _ => .ok none
  | .ok Json.null => .ok none
  | .ok v => (fromJson? v).map some

def getFieldWithDefault {α : Type} [FromJson α] (j : Json) (k : String) (d : α) : Except String α := do
  match ← getOptField? j k with
  | some v => return v
  | none => return d

def optToJson {α : Type} [ToJson α] : Option α → Json
  | none => Json.null
  | some v => toJson v

/-! ### 2. Primitive IDs, `MemoryType`, `DimVal`, `ConstBuffer` -/

instance : ToJson Var where toJson v := toJson v.id
instance : FromJson Var where fromJson? j := (fromJson? (α := Nat) j).map Var.mk

instance : ToJson OpId where toJson id := toJson id.id
instance : FromJson OpId where fromJson? j := (fromJson? (α := Nat) j).map OpId.mk

instance : ToJson CopyOpId where toJson id := toJson id.id
instance : FromJson CopyOpId where fromJson? j := (fromJson? (α := Nat) j).map CopyOpId.mk

instance : ToJson ExprFnId where toJson id := toJson id.id
instance : FromJson ExprFnId where fromJson? j := (fromJson? (α := Nat) j).map ExprFnId.mk

instance : ToJson FuncId where toJson id := toJson id.id
instance : FromJson FuncId where fromJson? j := (fromJson? (α := Nat) j).map FuncId.mk

instance : ToJson MemoryType where
  toJson
    | .automatic => "automatic"
    | .stack     => "stack"
    | .heap      => "heap"

instance : FromJson MemoryType where
  fromJson? j := do
    match ← fromJson? (α := String) j with
    | "automatic" => return .automatic
    | "stack"     => return .stack
    | "heap"      => return .heap
    | s           => .error s!"unknown MemoryType: {s}"

instance : ToJson DimVal where
  toJson d := Json.mkObj [
    ("min", toJson d.min),
    ("max", toJson d.max),
    ("stride", toJson d.stride),
    ("fold_factor", toJson d.foldFactor)
  ]

instance : FromJson DimVal where
  fromJson? j := do
    let min ← j.getObjValAs? Int "min"
    let max ← j.getObjValAs? Int "max"
    let stride ← getFieldWithDefault j "stride" (0 : Int)
    let foldFactor ← getFieldWithDefault j "fold_factor" DimVal.unfolded
    return { min, max, stride, foldFactor }

def coordValPairToJson (p : Coord × Val) : Json :=
  Json.mkObj [("coord", toJson p.1), ("val", toJson p.2)]

def coordValPairFromJson (j : Json) : Except String (Coord × Val) := do
  let c ← j.getObjValAs? (List Int) "coord"
  let v ← j.getObjValAs? Int "val"
  return (c, v)

instance : ToJson ConstBuffer where
  toJson cb := Json.mkObj [
    ("elem_size", toJson cb.elemSize),
    ("dims", toJson cb.dims),
    ("entries", Json.arr (cb.entries.map coordValPairToJson).toArray),
    ("default_val", optToJson cb.defaultVal)
  ]

instance : FromJson ConstBuffer where
  fromJson? j := do
    let elemSize ← j.getObjValAs? Int "elem_size"
    let dims ← j.getObjValAs? (List DimVal) "dims"
    let entriesArr ← j.getObjValAs? (Array Json) "entries"
    let entries ← entriesArr.toList.mapM coordValPairFromJson
    let defaultVal ← getOptField? (α := Int) j "default_val"
    return { elemSize, dims, entries, defaultVal }

/-! ### 3. `BufferField`, `BinOp`, `Intrinsic`, `Expr`, `IntervalExpr`, `DimExpr` -/

instance : ToJson BufferField where
  toJson
    | .rank         => Json.mkObj [("kind", "rank")]
    | .elemSize     => Json.mkObj [("kind", "elem_size")]
    | .min d        => Json.mkObj [("kind", "min"), ("dim", toJson d)]
    | .max d        => Json.mkObj [("kind", "max"), ("dim", toJson d)]
    | .stride d     => Json.mkObj [("kind", "stride"), ("dim", toJson d)]
    | .foldFactor d => Json.mkObj [("kind", "fold_factor"), ("dim", toJson d)]

instance : FromJson BufferField where
  fromJson? j := do
    match ← j.getObjValAs? String "kind" with
    | "rank"        => return .rank
    | "elem_size"   => return .elemSize
    | "min"         => return .min (← j.getObjValAs? Nat "dim")
    | "max"         => return .max (← j.getObjValAs? Nat "dim")
    | "stride"      => return .stride (← j.getObjValAs? Nat "dim")
    | "fold_factor" => return .foldFactor (← j.getObjValAs? Nat "dim")
    | k             => .error s!"unknown BufferField: {k}"

instance : ToJson BinOp where
  toJson
    | .add => "add" | .sub => "sub" | .mul => "mul" | .div => "div" | .mod => "mod"
    | .min => "min" | .max => "max" | .eq  => "eq"  | .ne  => "ne"
    | .lt  => "lt"  | .le  => "le"  | .and => "and" | .or  => "or"

instance : FromJson BinOp where
  fromJson? j := do
    match ← fromJson? (α := String) j with
    | "add" => return .add | "sub" => return .sub | "mul" => return .mul
    | "div" => return .div | "mod" => return .mod | "min" => return .min
    | "max" => return .max | "eq"  => return .eq  | "ne"  => return .ne
    | "lt"  => return .lt  | "le"  => return .le  | "and" => return .and
    | "or"  => return .or
    | s     => .error s!"unknown BinOp: {s}"

instance : ToJson Intrinsic where
  toJson
    | .abs             => "abs"
    | .andThen         => "and_then"
    | .orElse          => "or_else"
    | .bufferAt        => "buffer_at"
    | .bufferSizeBytes => "buffer_size_bytes"
    | .semaphoreInit   => "semaphore_init"
    | .semaphoreSignal => "semaphore_signal"
    | .semaphoreWait   => "semaphore_wait"
    | .waitFor         => "wait_for"
    | .traceBegin      => "trace_begin"
    | .traceEnd        => "trace_end"
    | .free            => "free"
    | .validateBuffer  => "validate_buffer"

instance : FromJson Intrinsic where
  fromJson? j := do
    match ← fromJson? (α := String) j with
    | "abs"               => return .abs
    | "and_then"          => return .andThen
    | "or_else"           => return .orElse
    | "buffer_at"         => return .bufferAt
    | "buffer_size_bytes" => return .bufferSizeBytes
    | "semaphore_init"    => return .semaphoreInit
    | "semaphore_signal"  => return .semaphoreSignal
    | "semaphore_wait"    => return .semaphoreWait
    | "wait_for"          => return .waitFor
    | "trace_begin"       => return .traceBegin
    | "trace_end"         => return .traceEnd
    | "free"              => return .free
    | "validate_buffer"   => return .validateBuffer
    | s                   => .error s!"unknown Intrinsic: {s}"

partial def exprToJson : Expr → Json
  | .var sym => Json.mkObj [("tag", "var"), ("sym", toJson sym)]
  | .bufField sym f => Json.mkObj [("tag", "buf_field"), ("sym", toJson sym), ("field", toJson f)]
  | .const v => Json.mkObj [("tag", "const"), ("val", toJson v)]
  | .constBuf cb => Json.mkObj [("tag", "const_buf"), ("buf", toJson cb)]
  | .letE lets body =>
    Json.mkObj [
      ("tag", "let"),
      ("lets", Json.arr (lets.map fun (v, e) => Json.mkObj [("sym", toJson v), ("val", exprToJson e)]).toArray),
      ("body", exprToJson body)
    ]
  | .binOp op a b =>
    Json.mkObj [("tag", "bin_op"), ("op", toJson op), ("a", exprToJson a), ("b", exprToJson b)]
  | .not a => Json.mkObj [("tag", "not"), ("a", exprToJson a)]
  | .select c t f =>
    Json.mkObj [("tag", "select"), ("cond", exprToJson c), ("t", exprToJson t), ("f", exprToJson f)]
  | .intrinsic fn args =>
    Json.mkObj [
      ("tag", "intrinsic"),
      ("fn", toJson fn),
      ("args", Json.arr (args.map fun oe => match oe with | none => Json.null | some e => exprToJson e).toArray)
    ]
  | .call fnId args =>
    Json.mkObj [("tag", "call"), ("fn_id", toJson fnId), ("args", Json.arr (args.map exprToJson).toArray)]

partial def exprFromJson (j : Json) : Except String Expr := do
  match ← j.getObjValAs? String "tag" with
  | "var" => return .var (← j.getObjValAs? Var "sym")
  | "buf_field" =>
    return .bufField (← j.getObjValAs? Var "sym") (← j.getObjValAs? BufferField "field")
  | "const" => return .const (← j.getObjValAs? Int "val")
  | "const_buf" => return .constBuf (← j.getObjValAs? ConstBuffer "buf")
  | "let" =>
    let arr ← j.getObjValAs? (Array Json) "lets"
    let lets ← arr.toList.mapM fun item => do
      let v ← item.getObjValAs? Var "sym"
      let e ← exprFromJson (← item.getObjVal? "val")
      return (v, e)
    let body ← exprFromJson (← j.getObjVal? "body")
    return .letE lets body
  | "bin_op" =>
    let op ← j.getObjValAs? BinOp "op"
    let a ← exprFromJson (← j.getObjVal? "a")
    let b ← exprFromJson (← j.getObjVal? "b")
    return .binOp op a b
  | "not" => return .not (← exprFromJson (← j.getObjVal? "a"))
  | "select" =>
    let c ← exprFromJson (← j.getObjVal? "cond")
    let t ← exprFromJson (← j.getObjVal? "t")
    let f ← exprFromJson (← j.getObjVal? "f")
    return .select c t f
  | "intrinsic" =>
    let fn ← j.getObjValAs? Intrinsic "fn"
    let arr ← j.getObjValAs? (Array Json) "args"
    let args ← arr.toList.mapM fun item =>
      match item with | Json.null => .ok none | e => (exprFromJson e).map some
    return .intrinsic fn args
  | "call" =>
    let fnId ← j.getObjValAs? ExprFnId "fn_id"
    let arr ← j.getObjValAs? (Array Json) "args"
    let args ← arr.toList.mapM exprFromJson
    return .call fnId args
  | tag => .error s!"unknown Expr tag: {tag}"

instance : ToJson Expr where toJson := exprToJson
instance : FromJson Expr where fromJson? := exprFromJson

instance : ToJson IntervalExpr where
  toJson iv := Json.mkObj [("min", optToJson iv.min), ("max", optToJson iv.max)]

instance : FromJson IntervalExpr where
  fromJson? j := do
    let min ← getOptField? (α := Expr) j "min"
    let max ← getOptField? (α := Expr) j "max"
    return { min, max }

instance : ToJson DimExpr where
  toJson d := Json.mkObj [
    ("bounds", toJson d.bounds),
    ("stride", optToJson d.stride),
    ("fold_factor", optToJson d.foldFactor)
  ]

instance : FromJson DimExpr where
  fromJson? j := do
    let bounds ← j.getObjValAs? IntervalExpr "bounds"
    let stride ← getOptField? (α := Expr) j "stride"
    let foldFactor ← getOptField? (α := Expr) j "fold_factor"
    return { bounds, stride, foldFactor }

/-! ### 4. Input IR (`BufferExpr`, `Func`, `LoopNest`, `PipelineSpec`) -/

instance : ToJson BufferExpr where
  toJson b := Json.mkObj [
    ("sym", toJson b.sym),
    ("elem_size", toJson b.elemSize),
    ("dims", toJson b.dims),
    ("constant", optToJson b.constant),
    ("storage", toJson b.storage)
  ]

instance : FromJson BufferExpr where
  fromJson? j := do
    let sym ← j.getObjValAs? Var "sym"
    let elemSize ← j.getObjValAs? Expr "elem_size"
    let dims ← j.getObjValAs? (List DimExpr) "dims"
    let constant ← getOptField? (α := ConstBuffer) j "constant"
    let storage ← getFieldWithDefault j "storage" MemoryType.automatic
    return { sym, elemSize, dims, constant, storage }

instance : ToJson CallAttrs where
  toJson a := Json.mkObj [
    ("allow_in_place", toJson a.allowInPlace),
    ("min_rank", optToJson a.minRank),
    ("name", toJson a.name)
  ]

instance : FromJson CallAttrs where
  fromJson? j := do
    let allowInPlace ← getFieldWithDefault j "allow_in_place" (0 : Nat)
    let minRank ← getOptField? (α := Nat) j "min_rank"
    let name ← getFieldWithDefault j "name" ""
    return { allowInPlace, minRank, name }

instance : ToJson FuncInput where
  toJson inp := Json.mkObj [
    ("buffer", toJson inp.buffer),
    ("bounds", toJson inp.bounds),
    ("input_crop", toJson inp.inputCrop),
    ("output_crop", toJson inp.outputCrop),
    ("output_slice", Json.arr (inp.outputSlice.map optToJson).toArray)
  ]

instance : FromJson FuncInput where
  fromJson? j := do
    let buffer ← j.getObjValAs? Var "buffer"
    let bounds ← j.getObjValAs? (List IntervalExpr) "bounds"
    let inputCrop ← getFieldWithDefault j "input_crop" ([] : List IntervalExpr)
    let outputCrop ← getFieldWithDefault j "output_crop" ([] : List IntervalExpr)
    let sliceArr ← getFieldWithDefault j "output_slice" (#[] : Array Json)
    let outputSlice ← sliceArr.toList.mapM fun item =>
      match item with | Json.null => .ok none | e => (fromJson? (α := Expr) e).map some
    return { buffer, bounds, inputCrop, outputCrop, outputSlice }

instance : ToJson FuncOutput where
  toJson o := Json.mkObj [("buffer", toJson o.buffer), ("dims", toJson o.dims)]

instance : FromJson FuncOutput where
  fromJson? j := do
    let buffer ← j.getObjValAs? Var "buffer"
    let dims ← j.getObjValAs? (List Var) "dims"
    return { buffer, dims }

instance : ToJson FuncKind where
  toJson
    | .call opId scalars attrs =>
      Json.mkObj [
        ("kind", "call"),
        ("op_id", toJson opId),
        ("op_name", toJson (if attrs.name.isEmpty then opIdToName opId else attrs.name)),
        ("scalars", toJson scalars),
        ("attrs", toJson attrs)
      ]
    | .copy copyOpId isPadded =>
      Json.mkObj [
        ("kind", "copy"),
        ("copy_op_id", optToJson copyOpId),
        ("is_padded", toJson isPadded)
      ]

instance : FromJson FuncKind where
  fromJson? j := do
    match ← j.getObjValAs? String "kind" with
    | "call" =>
      let attrs ← getFieldWithDefault j "attrs" ({} : CallAttrs)
      let opId ← match ← getOptField? (α := OpId) j "op_id" with
        | some id => pure id
        | none =>
          let name ← match ← getOptField? (α := String) j "op_name" with
            | some n => pure n
            | none => pure attrs.name
          match opNameToId? name with
          | some id => pure id
          | none => .error s!"unknown op_name: {name}"
      let scalars ← getFieldWithDefault j "scalars" ([] : List Expr)
      let attrs' := if attrs.name.isEmpty then { attrs with name := opIdToName opId } else attrs
      return .call opId scalars attrs'
    | "copy" =>
      let copyOpId ← getOptField? (α := CopyOpId) j "copy_op_id"
      let isPadded ← getFieldWithDefault j "is_padded" false
      return .copy copyOpId isPadded
    | k => .error s!"unknown FuncKind: {k}"

instance : ToJson Func where
  toJson f := Json.mkObj [
    ("id", toJson f.id),
    ("kind", toJson f.kind),
    ("inputs", toJson f.inputs),
    ("outputs", toJson f.outputs)
  ]

instance : FromJson Func where
  fromJson? j := do
    let id ← j.getObjValAs? FuncId "id"
    let kind ← j.getObjValAs? FuncKind "kind"
    let inputs ← j.getObjValAs? (List FuncInput) "inputs"
    let outputs ← j.getObjValAs? (List FuncOutput) "outputs"
    return { id, kind, inputs, outputs }

instance : ToJson OutputDim where
  toJson od := Json.mkObj [("buf", toJson od.buf), ("dim", toJson od.dim)]

instance : FromJson OutputDim where
  fromJson? j := do
    return { buf := ← j.getObjValAs? Var "buf", dim := ← j.getObjValAs? Var "dim" }

instance : ToJson LoopNode where
  toJson ln := Json.mkObj [
    ("parent", toJson ln.parent),
    ("dims", toJson ln.dims),
    ("step", toJson ln.step),
    ("max_workers", toJson ln.maxWorkers)
  ]

instance : FromJson LoopNode where
  fromJson? j := do
    let parent ← getFieldWithDefault j "parent" (0 : Nat)
    let dims ← j.getObjValAs? (List OutputDim) "dims"
    let step ← getFieldWithDefault j "step" (Expr.const 1)
    let maxWorkers ← getFieldWithDefault j "max_workers" (Expr.const 1)
    return { parent, dims, step, maxWorkers }

instance : ToJson LoopNest where
  toJson ln := Json.mkObj [
    ("loops", toJson ln.loops),
    ("placements", Json.arr (ln.placements.map fun (v, r) => Json.mkObj [("buf", toJson v), ("loop", toJson r)]).toArray),
    ("stores", Json.arr (ln.stores.map fun (v, r) => Json.mkObj [("buf", toJson v), ("loop", toJson r)]).toArray)
  ]

instance : FromJson LoopNest where
  fromJson? j := do
    let loops ← getFieldWithDefault j "loops" ([] : List LoopNode)
    let pArr ← getFieldWithDefault j "placements" (#[] : Array Json)
    let placements ← pArr.toList.mapM fun item => do
      return (← item.getObjValAs? Var "buf", ← item.getObjValAs? Nat "loop")
    let sArr ← getFieldWithDefault j "stores" (#[] : Array Json)
    let stores ← sArr.toList.mapM fun item => do
      return (← item.getObjValAs? Var "buf", ← item.getObjValAs? Nat "loop")
    return { loops, placements, stores }

instance : ToJson BuildOptions where
  toJson o := Json.mkObj [
    ("no_checks", toJson o.noChecks),
    ("no_alias_buffers", toJson o.noAliasBuffers),
    ("trace", toJson o.trace)
  ]

instance : FromJson BuildOptions where
  fromJson? j := do
    let noChecks ← getFieldWithDefault j "no_checks" false
    let noAliasBuffers ← getFieldWithDefault j "no_alias_buffers" false
    let trace ← getFieldWithDefault j "trace" false
    return { noChecks, noAliasBuffers, trace }

instance : ToJson PipelineSpec where
  toJson spec := Json.mkObj [
    ("args", toJson spec.args),
    ("inputs", toJson spec.inputs),
    ("outputs", toJson spec.outputs),
    ("buffers", toJson spec.buffers),
    ("funcs", toJson spec.funcs),
    ("loops", toJson spec.loops),
    ("lets", Json.arr (spec.lets.map fun (v, e) => Json.mkObj [("sym", toJson v), ("val", toJson e)]).toArray),
    ("options", toJson spec.options)
  ]

instance : FromJson PipelineSpec where
  fromJson? j := do
    let args ← getFieldWithDefault j "args" ([] : List Var)
    let inputs ← j.getObjValAs? (List Var) "inputs"
    let outputs ← j.getObjValAs? (List Var) "outputs"
    let buffers ← j.getObjValAs? (List BufferExpr) "buffers"
    let funcs ← j.getObjValAs? (List Func) "funcs"
    let loops ← getFieldWithDefault j "loops" ({} : LoopNest)
    let letsArr ← getFieldWithDefault j "lets" (#[] : Array Json)
    let lets ← letsArr.toList.mapM fun item => do
      return (← item.getObjValAs? Var "sym", ← item.getObjValAs? Expr "val")
    let options ← getFieldWithDefault j "options" ({} : BuildOptions)
    return { args, inputs, outputs, buffers, funcs, loops, lets, options }

/-! ### 5. Output IR (`Stmt`, `Pipeline`) -/

partial def stmtToJson : Stmt → Json
  | .nop => Json.mkObj [("tag", "nop")]
  | .callStmt opId ins outs scalars attrs =>
    Json.mkObj [
      ("tag", "call_stmt"),
      ("op_id", toJson opId),
      ("op_name", toJson (if attrs.name.isEmpty then opIdToName opId else attrs.name)),
      ("inputs", toJson ins),
      ("outputs", toJson outs),
      ("scalars", toJson scalars),
      ("attrs", toJson attrs)
    ]
  | .copyStmt cid src srcX dst dstX pad? =>
    Json.mkObj [
      ("tag", "copy_stmt"),
      ("copy_op_id", optToJson cid),
      ("src", toJson src),
      ("src_x", toJson srcX),
      ("dst", toJson dst),
      ("dst_x", toJson dstX),
      ("pad", optToJson pad?)
    ]
  | .letStmt lets body isCl isCo maxS =>
    Json.mkObj [
      ("tag", "let_stmt"),
      ("lets", Json.arr (lets.map fun (v, e) => Json.mkObj [("sym", toJson v), ("val", toJson e)]).toArray),
      ("body", stmtToJson body),
      ("is_closure", toJson isCl),
      ("is_constant", toJson isCo),
      ("max_symbol_id", optToJson maxS)
    ]
  | .block ss =>
    Json.mkObj [("tag", "block"), ("stmts", Json.arr (ss.map stmtToJson).toArray)]
  | .loop sym mw bounds step? body =>
    Json.mkObj [
      ("tag", "loop"),
      ("sym", toJson sym),
      ("max_workers", toJson mw),
      ("bounds", toJson bounds),
      ("step", optToJson step?),
      ("body", stmtToJson body)
    ]
  | .allocate sym storage es dims body =>
    Json.mkObj [
      ("tag", "allocate"),
      ("sym", toJson sym),
      ("storage", toJson storage),
      ("elem_size", toJson es),
      ("dims", toJson dims),
      ("body", stmtToJson body)
    ]
  | .makeBuffer sym base? es? dims body =>
    Json.mkObj [
      ("tag", "make_buffer"),
      ("sym", toJson sym),
      ("base", optToJson base?),
      ("elem_size", optToJson es?),
      ("dims", toJson dims),
      ("body", stmtToJson body)
    ]
  | .cloneBuffer sym src body =>
    Json.mkObj [("tag", "clone_buffer"), ("sym", toJson sym), ("src", toJson src), ("body", stmtToJson body)]
  | .cropBuffer sym src bounds body =>
    Json.mkObj [
      ("tag", "crop_buffer"), ("sym", toJson sym), ("src", toJson src),
      ("bounds", toJson bounds), ("body", stmtToJson body)
    ]
  | .cropDim sym src d bounds body =>
    Json.mkObj [
      ("tag", "crop_dim"), ("sym", toJson sym), ("src", toJson src),
      ("dim", toJson d), ("bounds", toJson bounds), ("body", stmtToJson body)
    ]
  | .sliceBuffer sym src atC body =>
    Json.mkObj [
      ("tag", "slice_buffer"), ("sym", toJson sym), ("src", toJson src),
      ("at", Json.arr (atC.map optToJson).toArray), ("body", stmtToJson body)
    ]
  | .sliceDim sym src d atC body =>
    Json.mkObj [
      ("tag", "slice_dim"), ("sym", toJson sym), ("src", toJson src),
      ("dim", toJson d), ("at", toJson atC), ("body", stmtToJson body)
    ]
  | .transpose sym src dims body =>
    Json.mkObj [
      ("tag", "transpose"), ("sym", toJson sym), ("src", toJson src),
      ("dims", Json.arr (dims.map optToJson).toArray), ("body", stmtToJson body)
    ]
  | .async sym? task body =>
    Json.mkObj [
      ("tag", "async"), ("sym", optToJson sym?),
      ("task", stmtToJson task), ("body", stmtToJson body)
    ]
  | .check cond =>
    Json.mkObj [("tag", "check"), ("condition", toJson cond)]

partial def stmtFromJson (j : Json) : Except String Stmt := do
  match ← j.getObjValAs? String "tag" with
  | "nop" => return .nop
  | "call_stmt" =>
    let attrs ← getFieldWithDefault j "attrs" ({} : CallAttrs)
    let opId ← match ← getOptField? (α := OpId) j "op_id" with
      | some id => pure id
      | none =>
        let name ← match ← getOptField? (α := String) j "op_name" with
          | some n => pure n
          | none => pure attrs.name
        match opNameToId? name with
        | some id => pure id
        | none => .error s!"unknown call_stmt op_name: {name}"
    let ins ← getFieldWithDefault j "inputs" ([] : List Var)
    let outs ← getFieldWithDefault j "outputs" ([] : List Var)
    let scalars ← getFieldWithDefault j "scalars" ([] : List Expr)
    return .callStmt opId ins outs scalars attrs
  | "copy_stmt" =>
    let cid ← getOptField? (α := CopyOpId) j "copy_op_id"
    let src ← j.getObjValAs? Var "src"
    let srcX ← j.getObjValAs? (List Expr) "src_x"
    let dst ← j.getObjValAs? Var "dst"
    let dstX ← j.getObjValAs? (List Var) "dst_x"
    let pad? ← getOptField? (α := Var) j "pad"
    return .copyStmt cid src srcX dst dstX pad?
  | "let_stmt" =>
    let arr ← j.getObjValAs? (Array Json) "lets"
    let lets ← arr.toList.mapM fun item => do
      return (← item.getObjValAs? Var "sym", ← item.getObjValAs? Expr "val")
    let body ← stmtFromJson (← j.getObjVal? "body")
    let isCl ← getFieldWithDefault j "is_closure" false
    let isCo ← getFieldWithDefault j "is_constant" false
    let maxS ← getOptField? (α := Nat) j "max_symbol_id"
    return .letStmt lets body isCl isCo maxS
  | "block" =>
    let arr ← j.getObjValAs? (Array Json) "stmts"
    return .block (← arr.toList.mapM stmtFromJson)
  | "loop" =>
    let sym ← j.getObjValAs? Var "sym"
    let mw ← j.getObjValAs? Expr "max_workers"
    let bounds ← j.getObjValAs? IntervalExpr "bounds"
    let step? ← getOptField? (α := Expr) j "step"
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .loop sym mw bounds step? body
  | "allocate" =>
    let sym ← j.getObjValAs? Var "sym"
    let storage ← getFieldWithDefault j "storage" MemoryType.automatic
    let es ← j.getObjValAs? Expr "elem_size"
    let dims ← j.getObjValAs? (List DimExpr) "dims"
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .allocate sym storage es dims body
  | "make_buffer" =>
    let sym ← j.getObjValAs? Var "sym"
    let base? ← getOptField? (α := Expr) j "base"
    let es? ← getOptField? (α := Expr) j "elem_size"
    let dims ← j.getObjValAs? (List DimExpr) "dims"
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .makeBuffer sym base? es? dims body
  | "clone_buffer" =>
    let sym ← j.getObjValAs? Var "sym"
    let src ← j.getObjValAs? Var "src"
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .cloneBuffer sym src body
  | "crop_buffer" =>
    let sym ← j.getObjValAs? Var "sym"
    let src ← j.getObjValAs? Var "src"
    let bounds ← j.getObjValAs? (List IntervalExpr) "bounds"
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .cropBuffer sym src bounds body
  | "crop_dim" =>
    let sym ← j.getObjValAs? Var "sym"
    let src ← j.getObjValAs? Var "src"
    let d ← j.getObjValAs? Nat "dim"
    let bounds ← j.getObjValAs? IntervalExpr "bounds"
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .cropDim sym src d bounds body
  | "slice_buffer" =>
    let sym ← j.getObjValAs? Var "sym"
    let src ← j.getObjValAs? Var "src"
    let arr ← j.getObjValAs? (Array Json) "at"
    let atC ← arr.toList.mapM fun item =>
      match item with | Json.null => .ok none | e => (fromJson? (α := Expr) e).map some
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .sliceBuffer sym src atC body
  | "slice_dim" =>
    let sym ← j.getObjValAs? Var "sym"
    let src ← j.getObjValAs? Var "src"
    let d ← j.getObjValAs? Nat "dim"
    let atC ← j.getObjValAs? Expr "at"
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .sliceDim sym src d atC body
  | "transpose" =>
    let sym ← j.getObjValAs? Var "sym"
    let src ← j.getObjValAs? Var "src"
    let arr ← j.getObjValAs? (Array Json) "dims"
    let dims ← arr.toList.mapM fun item =>
      match item with | Json.null => .ok none | v => (fromJson? (α := Nat) v).map some
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .transpose sym src dims body
  | "async" =>
    let sym? ← getOptField? (α := Var) j "sym"
    let task ← stmtFromJson (← j.getObjVal? "task")
    let body ← stmtFromJson (← j.getObjVal? "body")
    return .async sym? task body
  | "check" =>
    return .check (← j.getObjValAs? Expr "condition")
  | tag => .error s!"unknown Stmt tag: {tag}"

instance : ToJson Stmt where toJson := stmtToJson
instance : FromJson Stmt where fromJson? := stmtFromJson

instance : ToJson Pipeline where
  toJson p := Json.mkObj [
    ("args", toJson p.args),
    ("inputs", toJson p.inputs),
    ("outputs", toJson p.outputs),
    ("body", toJson p.body)
  ]

instance : FromJson Pipeline where
  fromJson? j := do
    let args ← getFieldWithDefault j "args" ([] : List Var)
    let inputs ← j.getObjValAs? (List Var) "inputs"
    let outputs ← j.getObjValAs? (List Var) "outputs"
    let body ← j.getObjValAs? Stmt "body"
    return { args, inputs, outputs, body }

/-! ### 6. Concrete Runtime Buffers & Differential Test Cases -/

/-- Wire representation of a concrete buffer (metadata + cell values). -/
structure ConcreteBuf where
  elemSize : Int := 4
  dims     : List DimVal
  entries  : List (Coord × Val) := []
  deriving Repr, Inhabited

instance : ToJson ConcreteBuf where
  toJson cb := Json.mkObj [
    ("elem_size", toJson cb.elemSize),
    ("dims", toJson cb.dims),
    ("entries", Json.arr (cb.entries.map coordValPairToJson).toArray)
  ]

instance : FromJson ConcreteBuf where
  fromJson? j := do
    let elemSize ← getFieldWithDefault j "elem_size" (4 : Int)
    let dims ← j.getObjValAs? (List DimVal) "dims"
    let entriesArr ← getFieldWithDefault j "entries" (#[] : Array Json)
    let entries ← entriesArr.toList.mapM coordValPairFromJson
    return { elemSize, dims, entries }

/-- A complete differential test case exchanged between C++ and `slinky_oracle`. -/
structure DiffCase where
  schemaVersion   : Nat := 1
  name            : String
  spec            : PipelineSpec
  args            : List Int := []
  inBufs          : List ConcreteBuf
  outBufs         : List ConcreteBuf
  cppBuildOk      : Option Bool := none
  cppOutputs      : Option (List ConcreteBuf) := none
  cppPipeline     : Option Pipeline := none
  checkConcurrent : Bool := false
  deriving Repr

instance : ToJson DiffCase where
  toJson dc := Json.mkObj [
    ("schema_version", toJson dc.schemaVersion),
    ("name", toJson dc.name),
    ("spec", toJson dc.spec),
    ("args", toJson dc.args),
    ("in_bufs", toJson dc.inBufs),
    ("out_bufs", toJson dc.outBufs),
    ("cpp_build_ok", optToJson dc.cppBuildOk),
    ("cpp_outputs", optToJson dc.cppOutputs),
    ("cpp_pipeline", optToJson dc.cppPipeline),
    ("check_concurrent", toJson dc.checkConcurrent)
  ]

instance : FromJson DiffCase where
  fromJson? j := do
    let schemaVersion ← getFieldWithDefault j "schema_version" (1 : Nat)
    let name ← j.getObjValAs? String "name"
    let spec ← j.getObjValAs? PipelineSpec "spec"
    let args ← getFieldWithDefault j "args" ([] : List Int)
    let inBufs ← j.getObjValAs? (List ConcreteBuf) "in_bufs"
    let outBufs ← j.getObjValAs? (List ConcreteBuf) "out_bufs"
    let cppBuildOk ← getOptField? (α := Bool) j "cpp_build_ok"
    let cppOutputs ← getOptField? (α := List ConcreteBuf) j "cpp_outputs"
    let cppPipeline ← getOptField? (α := Pipeline) j "cpp_pipeline"
    let checkConcurrent ← getFieldWithDefault j "check_concurrent" false
    return { schemaVersion, name, spec, args, inBufs, outBufs, cppBuildOk, cppOutputs, cppPipeline, checkConcurrent }

/-- Structured diagnostic result emitted by `slinky_oracle`. -/
structure OracleResult where
  name    : String
  mode    : String
  ok      : Bool
  message : String
  deriving Repr, Inhabited

instance : ToJson OracleResult where
  toJson r := Json.mkObj [
    ("name", toJson r.name),
    ("mode", toJson r.mode),
    ("ok", toJson r.ok),
    ("message", toJson r.message)
  ]

end Slinky.Interop
