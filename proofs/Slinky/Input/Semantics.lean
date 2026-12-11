/-
Schedule-independent functional (denotational) semantics for the Input IR.
Buffers denote pure mathematical arrays (`MathBuf`), opaque `func`s denote pure functions
satisfying a bounds-locality contract (`RespectsBounds`), and `copy` funcs have direct
mathematical copy/crop/slice/pad semantics.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Input.IR
public import Slinky.Input.WellFormed

@[expose] public section

namespace Slinky

/-- Pure mathematical multi-dimensional buffer (no pointers, strides, or folding).
    `dims` carries logical domain bounds / broadcast metadata; `data` maps logical
    coordinates to element values. -/
structure MathBuf where
  rank     : Nat
  elemSize : Int
  dims     : List DimVal
  data     : Coord → Option Val

namespace MathBuf

def dim (m : MathBuf) (d : Nat) : DimVal :=
  m.dims.getD d DimVal.broadcast

def domain (m : MathBuf) : Box :=
  m.dims.map DimVal.bounds

def ContainsCoord (m : MathBuf) (c : Coord) : Prop :=
  ∀ (i : Nat) (d : DimVal), m.dims[i]? = some d → d.Contains (c.getD i 0)

def containsCoord (m : MathBuf) (c : Coord) : Bool :=
  (m.dims.zipIdx).all fun (d, i) => d.contains (c.getD i 0)

/-- Construct a `MathBuf` directly from a `ConstBuffer`. -/
def ofConst (cb : ConstBuffer) : MathBuf :=
  { rank := cb.dims.length
    elemSize := cb.elemSize
    dims := cb.dims
    data := cb.read }

/-- Whether coordinate `c` satisfies an evaluated optional-endpoint box
    (where `none` means unbounded in that direction). -/
def CoordInOptBox (box : List (Option Int × Option Int)) (c : Coord) : Prop :=
  ∀ (d : Nat) (lo? hi? : Option Int),
    box[d]? = some (lo?, hi?) →
    (∀ lo, lo? = some lo → lo ≤ c.getD d 0) ∧
    (∀ hi, hi? = some hi → c.getD d 0 ≤ hi)

def coordInOptBox (box : List (Option Int × Option Int)) (c : Coord) : Bool :=
  (box.zipIdx).all fun ((lo?, hi?), d) =>
    let x := c.getD d 0
    (match lo? with | some lo => lo ≤ x | none => true) &&
    (match hi? with | some hi => x ≤ hi | none => true)

/-- Two mathematical buffers agree on every coordinate inside `box`. -/
def AgreeOnOptBox (box : List (Option Int × Option Int)) (m₁ m₂ : MathBuf) : Prop :=
  ∀ c : Coord, CoordInOptBox box c → m₁.data c = m₂.data c

/-- Two mathematical buffers agree on every coordinate inside `m₁`'s domain. -/
def AgreeOnDomain (dims : List DimVal) (m₁ m₂ : MathBuf) : Prop :=
  ∀ c : Coord, (∀ (i : Nat) (d : DimVal), dims[i]? = some d → d.Contains (c.getD i 0)) →
    m₁.data c = m₂.data c

end MathBuf

/-- Pure mathematical denotation of an opaque `func` callback (`FuncKind.call`).
    Maps evaluated scalar arguments, input mathematical buffers, output index, and
    output coordinate to the computed value at that coordinate. -/
abbrev OpSpec :=
  (scalars : List Int) → (inBufs : List MathBuf) → (outIdx : Nat) → Coord → Option Val

/-- Functional interpretation environment for pure expressions and opaque `func` operations. -/
structure OpEnv where
  exprFns : PureExprEnv := PureExprEnv.empty
  ops     : OpId → Option OpSpec := fun _ => none

namespace OpEnv

def empty : OpEnv := {}

end OpEnv

/-- Bind output dimension variables `dims` to coordinate `c` in `env`. -/
def bindOutputCoords (env : Env) (dims : List Var) (c : Coord) : Env :=
  (dims.zipIdx).foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) env

/-- Bounds-locality contract for an opaque `OpSpec`:
    for every output `o = f.outputs[j]` and every coordinate `c`, the output value
    `opSpec scalars inBufs j c` depends ONLY on the values of each input `f.inputs[i]`
    within the required box `evalPureBox (bindOutputCoords ρ o.dims c) inp.bounds`. -/
def RespectsBounds (fnEnv : PureExprEnv) (opSpec : OpSpec)
    (f : Func) (ρ : Env) (scalars : List Int) : Prop :=
  ∀ (in₁ in₂ : List MathBuf) (j : Nat) (o : FuncOutput) (c : Coord),
    f.outputs[j]? = some o →
    in₁.length = f.inputs.length →
    in₂.length = f.inputs.length →
    (∀ (i : Nat) (inp : FuncInput) (b₁ b₂ : MathBuf) (reqBox : List (Option Int × Option Int)),
      f.inputs[i]? = some inp →
      in₁[i]? = some b₁ → in₂[i]? = some b₂ →
      evalPureBox fnEnv (bindOutputCoords ρ o.dims c) inp.bounds = .ok reqBox →
      MathBuf.AgreeOnOptBox reqBox b₁ b₂) →
    opSpec scalars in₁ j c = opSpec scalars in₂ j c

/-- Shift invariance above `minRank` (justifies `remove_pure_dims` when `attrs.minRank` is set). -/
def ShiftInvariantAbove (minRank : Nat) (opSpec : OpSpec) : Prop :=
  ∀ (scalars : List Int) (inBufs : List MathBuf) (j : Nat) (c₁ c₂ : Coord),
    (∀ d < minRank, c₁.getD d 0 = c₂.getD d 0) →
    opSpec scalars inBufs j c₁ = opSpec scalars inBufs j c₂

/-- Drop coordinate indices where `slices[d]? = some (some _)`, matching `unsliced_dim`. -/
def dropSlicedCoords (slices : List (Option Expr)) (c : Coord) : Coord :=
  (c.zipIdx).filterMap fun (x, d) =>
    match slices[d]? with
    | some (some _) => none
    | _ => some x

/-- Evaluate a single copy input edge at output coordinate `c`.
    Returns `some v` if `c` falls in this input's output slice & crop and maps to a valid
    in-bounds source coordinate (or falls back to `pad?` when `isPadded`). -/
def evalCopyInputAt (fnEnv : PureExprEnv) (ρ : Env) (o : FuncOutput)
    (inp : FuncInput) (srcBuf : MathBuf) (padBuf? : Option MathBuf) (c : Coord) : Option Val :=
  -- 1. Check outputSlice match on every sliced output dimension.
  let sliceOk := (inp.outputSlice.zipIdx).all fun (sliceE?, d) =>
    match sliceE? with
    | none => true
    | some e =>
      match evalPureInt fnEnv ρ e with
      | .ok v => c.getD d 0 == v
      | .error _ => false
  if !sliceOk then none
  else
    -- 2. Check outputCrop membership.
    let outCropOk :=
      match evalPureBox fnEnv ρ inp.outputCrop with
      | .ok box => MathBuf.coordInOptBox box c
      | .error _ => false
    if !outCropOk then none
    else
      -- 3. Map unsliced output coordinates via `inp.bounds` point expressions to source coords.
      let cUnsliced := dropSlicedCoords inp.outputSlice c
      let ρc := bindOutputCoords ρ o.dims cUnsliced
      let srcCoord? : Option Coord :=
        inp.bounds.mapM fun iv =>
          match iv.min with
          | some e => (evalPureInt fnEnv ρc e).toOption
          | none => none
      match srcCoord? with
      | none => none
      | some cSrc =>
        let inCropOk :=
          match evalPureBox fnEnv ρ inp.inputCrop with
          | .ok box => MathBuf.coordInOptBox box cSrc
          | .error _ => false
        if inCropOk && srcBuf.containsCoord cSrc then
          srcBuf.data cSrc
        else
          match padBuf? with
          | some padBuf => padBuf.data c
          | none => none

/-- Functional value of a `FuncKind.copy` at output coordinate `c`.
    - For padded copy (`isPadded = true`): reads `inputs[0]` with `inputs[1]` as padding.
    - For unpadded / multi-input copy (`make_copy`, `make_concat`, `make_stack`):
      evaluates each input edge in order, keeping the last matching write (disjoint regions
      in concat/stack). -/
def evalCopyFuncAt (fnEnv : PureExprEnv) (ρ : Env) (isPadded : Bool)
    (inputs : List (FuncInput × MathBuf)) (o : FuncOutput) (c : Coord) : Option Val :=
  if isPadded then
    match inputs with
    | [(srcInp, srcBuf), (_, padBuf)] =>
      evalCopyInputAt fnEnv ρ o srcInp srcBuf (some padBuf) c
    | _ => none
  else
    inputs.foldl (fun acc (inp, srcBuf) =>
      match evalCopyInputAt fnEnv ρ o inp srcBuf none c with
      | some v => some v
      | none => acc) none

/-- Build the top-level pure environment `ρ` for a `PipelineSpec` from concrete scalar arguments,
    external input/output buffer descriptors (for metadata references like `buffer_min(a, 1)`),
    and user-supplied top-level `lets`. -/
def buildSpecEnv (fnEnv : PureExprEnv) (spec : PipelineSpec)
    (argVals : List Int) (inMeta outMeta : List BufferVal) : Except EvalError Env := do
  let env0 := Env.empty
  let env1 := (spec.args.zip argVals).foldl (fun e (v, x) => e.set v (.int x)) env0
  let env2 := (spec.inputs.zip inMeta).foldl (fun e (v, b) => e.set v (.buf b)) env1
  let env3 := (spec.outputs.zip outMeta).foldl (fun e (v, b) => e.set v (.buf b)) env2
  spec.lets.foldlM (fun e (v, expr) => do
    let rv ← evalPureExpr fnEnv e expr
    .ok (e.set v rv)) env3

/-- External buffer constraint check matching `check_buffer` and `check_buffer_constraints`
    in `slinky/builder/pipeline.cc` lines 1738–1758. -/
def SatisfiesBufferConstraint (fnEnv : PureExprEnv) (ρ : Env)
    (bExpr : BufferExpr) (bVal : BufferVal) (isOutput : Bool) : Prop :=
  bVal.rank = bExpr.dims.length ∧
  bVal.validate = true ∧
  evalPureInt fnEnv ρ bExpr.elemSize = .ok bVal.elemSize ∧
  ∀ (d : Nat) (de : DimExpr), bExpr.dims[d]? = some de →
    let dv := bVal.dim d
    (∀ e, de.bounds.min = some e → evalPureInt fnEnv ρ e = .ok dv.min) ∧
    (∀ e, de.bounds.max = some e → evalPureInt fnEnv ρ e = .ok dv.max) ∧
    (dv.extent ≠ 1 → ∀ e, de.stride = some e → evalPureInt fnEnv ρ e = .ok dv.stride) ∧
    (dv.extent ≠ 1 → ∀ e, de.foldFactor = some e → evalPureInt fnEnv ρ e = .ok dv.foldFactor) ∧
    (isOutput = true → dv.foldFactor ≤ 0 ∨ dv.extent ≤ dv.foldFactor)

/-- Relational equation specifying that `valMap` satisfies a single `Func` `f` under `opEnv` and `ρ`. -/
def FuncSatisfied (opEnv : OpEnv) (ρ : Env) (f : Func)
    (valMap : Var → Option MathBuf) : Prop :=
  ∃ (inBufs : List MathBuf),
    inBufs.length = f.inputs.length ∧
    (∀ (i : Nat) (inp : FuncInput), f.inputs[i]? = some inp →
      ∃ b, valMap inp.buffer = some b ∧ inBufs[i]? = some b) ∧
    match f.kind with
    | .call opId scalarExprs _ =>
      ∃ (opSpec : OpSpec) (scalars : List Int),
        opEnv.ops opId = some opSpec ∧
        scalarExprs.mapM (evalPureInt opEnv.exprFns ρ) = .ok scalars ∧
        ∀ (j : Nat) (o : FuncOutput), f.outputs[j]? = some o →
          ∃ outBuf, valMap o.buffer = some outBuf ∧
            ∀ c : Coord, outBuf.data c = opSpec scalars inBufs j c
    | .copy _ isPadded =>
      ∀ (o : FuncOutput), o ∈ f.outputs →
        ∃ outBuf, valMap o.buffer = some outBuf ∧
          ∀ c : Coord, outBuf.data c = evalCopyFuncAt opEnv.exprFns ρ isPadded (f.inputs.zip inBufs) o c

/-- Schedule-independent denotational semantics of a `PipelineSpec`:
    `EvalFuncGraph opEnv spec args inBufs outMeta outBufs` holds when there exists a
    valuation `valMap` assigning a `MathBuf` to every buffer in the DAG satisfying all
    input bindings, constant buffers, and `Func` equations, whose output buffers match
    `outBufs` on the caller-requested `outMeta` domains. -/
def EvalFuncGraph (opEnv : OpEnv) (spec : PipelineSpec)
    (argVals : List Int) (inMeta : List BufferVal) (inBufs : List MathBuf)
    (outMeta : List BufferVal) (outBufs : List MathBuf) : Prop :=
  inMeta.length = spec.inputs.length ∧
  inBufs.length = spec.inputs.length ∧
  outMeta.length = spec.outputs.length ∧
  outBufs.length = spec.outputs.length ∧
  ∃ (ρ : Env) (valMap : Var → Option MathBuf),
    buildSpecEnv opEnv.exprFns spec argVals inMeta outMeta = .ok ρ ∧
    (∀ (i : Nat) (v : Var) (b : MathBuf),
      spec.inputs[i]? = some v → inBufs[i]? = some b → valMap v = some b) ∧
    (∀ (bExpr : BufferExpr) (cb : ConstBuffer),
      bExpr ∈ spec.buffers → bExpr.constant = some cb →
      valMap bExpr.sym = some (MathBuf.ofConst cb)) ∧
    (∀ f ∈ spec.funcs, FuncSatisfied opEnv ρ f valMap) ∧
    (∀ (j : Nat) (v : Var) (om : BufferVal) (ob : MathBuf),
      spec.outputs[j]? = some v → outMeta[j]? = some om → outBufs[j]? = some ob →
      ∃ mb, valMap v = some mb ∧ MathBuf.AgreeOnDomain om.dims mb ob)

/-- **Schedule independence theorem** (immediate by construction):
    replacing `spec.loops` with any other `LoopNest` schedule leaves `EvalFuncGraph` identical. -/
theorem evalFuncGraph_schedule_independent (opEnv : OpEnv) (spec : PipelineSpec)
    (loops' : LoopNest) (argVals : List Int) (inMeta : List BufferVal)
    (inBufs : List MathBuf) (outMeta : List BufferVal) (outBufs : List MathBuf) :
    EvalFuncGraph opEnv { spec with loops := loops' } argVals inMeta inBufs outMeta outBufs ↔
    EvalFuncGraph opEnv spec argVals inMeta inBufs outMeta outBufs := by
  rfl

/-- Executable evaluator for `PipelineSpec` when `spec.funcs` are already listed in
    producer-before-consumer order (for `#eval` and `#guard` sanity tests). -/
def evalFuncGraphOrdered (opEnv : OpEnv) (spec : PipelineSpec)
    (argVals : List Int) (inMeta : List BufferVal) (inBufs : List MathBuf)
    (outMeta : List BufferVal) : Except EvalError (List MathBuf) := do
  let ρ ← buildSpecEnv opEnv.exprFns spec argVals inMeta outMeta
  let initMap : Var → Option MathBuf := fun sym =>
    match (spec.inputs.zip inBufs).find? (fun (v, _) => v == sym) with
    | some (_, mb) => some mb
    | none =>
      match spec.findBuffer? sym with
      | some bExpr => bExpr.constant.map MathBuf.ofConst
      | none => none
  let finalMap ← spec.funcs.foldlM (fun valMap f => do
    let inMBs ← f.inputs.mapM fun inp =>
      match valMap inp.buffer with
      | some b => .ok b
      | none => .error (.unboundVar inp.buffer)
    match f.kind with
    | .call opId scalarExprs _ =>
      let opSpec ← match opEnv.ops opId with
        | some s => .ok s
        | none => .error (.unknownOp opId)
      let scalars ← scalarExprs.mapM (evalPureInt opEnv.exprFns ρ)
      .ok ((f.outputs.zipIdx).foldl (fun vm (o, j) =>
        let elemSize := match spec.findBuffer? o.buffer with
          | some be => (evalPureInt opEnv.exprFns ρ be.elemSize).toOption.getD 0
          | none => 0
        let mb : MathBuf :=
          { rank := o.dims.length
            elemSize := elemSize
            dims := []
            data := fun c => opSpec scalars inMBs j c }
        fun x => if x == o.buffer then some mb else vm x) valMap)
    | .copy _ isPadded =>
      .ok (f.outputs.foldl (fun vm o =>
        let elemSize := match spec.findBuffer? o.buffer with
          | some be => (evalPureInt opEnv.exprFns ρ be.elemSize).toOption.getD 0
          | none => 0
        let mb : MathBuf :=
          { rank := o.dims.length
            elemSize := elemSize
            dims := []
            data := fun c => evalCopyFuncAt opEnv.exprFns ρ isPadded (f.inputs.zip inMBs) o c }
        fun x => if x == o.buffer then some mb else vm x) valMap)
  ) initMap
  (spec.outputs.zip outMeta).mapM fun (sym, om) =>
    match finalMap sym with
    | some mb => .ok { mb with rank := om.rank, elemSize := om.elemSize, dims := om.dims }
    | none => .error (.unboundVar sym)

end Slinky
