/-
Top-level correctness specifications linking the functional Input IR (`PipelineSpec`)
and the imperative Output IR (`Pipeline`) across `build_pipeline`.

Defines:
- `readMathBuf`: abstraction from runtime `(Heap, BufferVal)` to functional `MathBuf`
- `CallbackMatchesSpec` / `RuntimeOpEnv.Refines`: contract linking opaque runtime callbacks
  to functional `OpSpec`s (including bounds locality, shift invariance, and cell-level framing)
- `OutputsMatchFunctional` and `HeapFrame`
- `BuildPipelineSound`, `BuildPipelineComplete`, and `BuildPipelineConcSound`
-/

module

public import Slinky.Input.Semantics
public import Slinky.Output.Semantics
public import Slinky.Output.Concurrent

@[expose] public section

namespace Slinky

/-- Possible build-time rejection errors returned by a verified `build_pipeline`. -/
inductive BuildError where
  | invalidGraph (msg : String)
  | invalidSchedule (msg : String)
  | cyclicDependencies (msg : String)
  | unsupportedFeature (msg : String)
  deriving DecidableEq, Repr

/-- Observe a concrete runtime `BufferVal` in `Heap` as a pure functional `MathBuf`. -/
def readMathBuf (h : Heap) (b : BufferVal) : MathBuf :=
  { rank := b.rank
    elemSize := b.elemSize
    dims := b.dims
    data := fun c => h.readBuf b c }

/-- Frame lemma: if `b` is backed by an existing allocation not in `modified`,
    `Heap.SameOutside` preserves `readMathBuf h b`. -/
theorem readMathBuf_sameOutside {modified : List AllocId} {h₀ h₁ : Heap}
    (hframe : Heap.SameOutside modified h₀ h₁) {b : BufferVal}
    (hnot : ∀ id, b.backing = .alloc id → id ∉ modified ∧ (h₀.get? id).isSome) :
    readMathBuf h₁ b = readMathBuf h₀ b := by
  unfold readMathBuf
  congr 1
  funext c
  unfold Heap.readBuf
  cases hcont : b.containsCoord c
  · simp
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    cases hback : b.backing with
    | none => rfl
    | const cb => rfl
    | alloc id =>
      obtain ⟨hid, hex⟩ := hnot id hback
      cases hg₀ : h₀.get? id with
      | none => simp [hg₀] at hex
      | some a =>
        have hg₁ := hframe id a hid hg₀
        simp [hg₀, hg₁]

/-- Whether folded storage key `key` in allocation `id` lies within the written domain
    of some non-empty output buffer in `outBufs`. -/
def CellInWrittenRegion (outBufs : List BufferVal) (id : AllocId)
    (allocDims : List DimVal) (key : Coord) : Prop :=
  ∃ ob ∈ outBufs,
    ob.backing = .alloc id ∧
    ob.isEmpty = false ∧
    ∃ c : Coord, ob.ContainsCoord c ∧ foldCoord allocDims (ob.toAllocCoord c) = key

/-- Output buffer non-self-aliasing precondition: within its cropped bounds, no folded dimension
    wraps onto itself (`foldFactor ≤ 0 ∨ extent ≤ foldFactor`). -/
def NonSelfAliased (b : BufferVal) : Prop :=
  ∀ d ∈ b.dims, d.stride = 0 ∨ d.foldFactor ≤ 0 ∨ d.extent ≤ d.foldFactor

/-- Structural validity of runtime buffer arguments passed to a `call_stmt`. -/
def ValidCallArgs (f : Func) (attrs : CallAttrs)
    (inBufs outBufs : List BufferVal) (h : Heap) : Prop :=
  inBufs.length = f.inputs.length ∧
  outBufs.length = f.outputs.length ∧
  -- All non-null input and output allocations are live in `h`.
  (∀ b ∈ inBufs, ∀ id, b.backing = .alloc id → h.isLive id = true) ∧
  (∀ b ∈ outBufs, ∀ id, b.backing = .alloc id → h.isLive id = true) ∧
  -- Output buffers do not self-alias within their cropped bounds.
  (∀ b ∈ outBufs, NonSelfAliased b) ∧
  -- Distinct non-empty output buffers do not alias the same allocation.
  (∀ (j₁ j₂ : Nat) (o₁ o₂ : BufferVal) (id : AllocId),
    j₁ ≠ j₂ → outBufs[j₁]? = some o₁ → outBufs[j₂]? = some o₂ →
    o₁.isEmpty = false → o₂.isEmpty = false →
    o₁.backing = .alloc id → o₂.backing ≠ .alloc id) ∧
  -- Input-output aliasing is permitted only when declared in `attrs.allowInPlace`.
  (∀ (i j : Nat) (ib ob : BufferVal) (id : AllocId),
    inBufs[i]? = some ib → outBufs[j]? = some ob →
    ib.isEmpty = false → ob.isEmpty = false →
    ib.backing = .alloc id → ob.backing = .alloc id →
    attrs.allowsInPlace j i f.inputs.length = true)

/-- Soundness and cell-level framing contract for a concrete `RuntimeCallback`
    with respect to its functional `OpSpec`:
    whenever `cb` succeeds on `(inBufs, outBufs, scalars, h)`, yielding `h'`:
    1. Every coordinate `c` in each non-empty output buffer `outBufs[j]` receives
       `opSpec scalars (inBufs.map (readMathBuf h)) j c`.
    2. Cells in output allocations outside the cropped written region are untouched.
    3. All allocations not backing `outBufs` are completely untouched (`Heap.SameOutside`). -/
def CallbackMatchesSpec (cb : RuntimeCallback) (opSpec : OpSpec) : Prop :=
  ∀ (inBufs outBufs : List BufferVal) (scalars : List Int) (h h' : Heap),
    cb inBufs outBufs scalars h = .ok h' →
    -- 1. Output cells within each non-null, non-empty output crop match `opSpec`.
    (∀ (j : Nat) (ob : BufferVal),
      outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c →
        h'.readBuf ob c = opSpec scalars (inBufs.map (readMathBuf h)) j c) ∧
    -- 2. Output allocations keep metadata/liveness and preserve cells outside the written region.
    (∀ (ob : BufferVal) (id : AllocId) (a : Alloc),
      ob ∈ outBufs → ob.backing = .alloc id → h.get? id = some a →
      ∃ a' : Alloc,
        h'.get? id = some a' ∧
        a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
        a'.storage = a.storage ∧ a'.alive = a.alive ∧
        ∀ key : Coord, ¬ CellInWrittenRegion outBufs id a.dims key →
          a'.cells key = a.cells key) ∧
    -- 3. All other allocations are completely untouched.
    Heap.SameOutside (outBufs.filterMap BufferVal.allocId?) h h'

/-- Progress / totality contract for a concrete `RuntimeCallback`:
    whenever valid, live, sufficiently large input buffers and valid output buffers are supplied
    (and `opSpec` is defined on all output coordinates), `cb` succeeds without error. -/
def CallbackTotalOnValid (f : Func) (attrs : CallAttrs)
    (cb : RuntimeCallback) (opSpec : OpSpec) : Prop :=
  ∀ (inBufs outBufs : List BufferVal) (scalars : List Int) (h : Heap),
    ValidCallArgs f attrs inBufs outBufs h →
    (∀ (j : Nat) (ob : BufferVal),
      outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c →
        (opSpec scalars (inBufs.map (readMathBuf h)) j c).isSome) →
    ∃ h' : Heap, cb inBufs outBufs scalars h = .ok h'

/-- Full refinement relation between a runtime callback environment `rtEnv` and a functional
    specification environment `opEnv` for a given `PipelineSpec`. -/
structure RuntimeOpEnv.Refines (rtEnv : RuntimeOpEnv) (opEnv : OpEnv)
    (spec : PipelineSpec) : Prop where
  exprFns_eq : rtEnv.exprFns = opEnv.exprFns
  ops_refine :
    ∀ f ∈ spec.funcs, ∀ opId scalarExprs attrs,
      f.kind = .call opId scalarExprs attrs →
      ∃ (opSpec : OpSpec) (cb : RuntimeCallback),
        opEnv.ops opId = some opSpec ∧
        rtEnv.ops opId = some cb ∧
        CallbackMatchesSpec cb opSpec ∧
        CallbackTotalOnValid f attrs cb opSpec ∧
        (∀ (ρ : Env) (scalars : List Int),
          scalarExprs.mapM (evalPureInt opEnv.exprFns ρ) = .ok scalars →
          RespectsBounds opEnv.exprFns opSpec f ρ scalars) ∧
        (∀ minRank, attrs.minRank = some minRank → ShiftInvariantAbove minRank opSpec)

/-- Validity of caller-supplied external arguments, input buffers, and output buffers in `h₀`. -/
def ExternalInputsValid (opEnv : OpEnv) (spec : PipelineSpec)
    (argVals : List Int) (inBufs outBufs : List BufferVal) (h₀ : Heap) : Prop :=
  argVals.length = spec.args.length ∧
  inBufs.length = spec.inputs.length ∧
  outBufs.length = spec.outputs.length ∧
  -- External input & output allocations are live in `h₀`.
  (∀ b ∈ inBufs, ∀ id, b.backing = .alloc id → h₀.isLive id = true) ∧
  (∀ b ∈ outBufs, ∀ id, b.backing = .alloc id → h₀.isLive id = true) ∧
  -- Non-empty output buffers have mutable heap backing, non-broadcast dimensions, and
  -- injective storage mappings; all external buffer coordMaps reference only in-range axes.
  (∀ ob ∈ outBufs, ob.isEmpty = false → ∃ id, ob.backing = .alloc id) ∧
  (∀ ob ∈ outBufs, ∀ d ∈ ob.dims, d.stride ≠ 0) ∧
  (∀ b ∈ inBufs ++ outBufs, ∀ ae ∈ b.coordMap, ∀ p ∈ ae.terms, p.1 < b.rank) ∧
  (∀ ob ∈ outBufs, ∀ id a, ob.backing = .alloc id → h₀.get? id = some a →
    ∀ c₁ c₂ : Coord, ob.ContainsCoord c₁ → ob.ContainsCoord c₂ →
      foldCoord a.dims (ob.toAllocCoord c₁) = foldCoord a.dims (ob.toAllocCoord c₂) →
      ∀ d < ob.rank, c₁.getD d 0 = c₂.getD d 0) ∧
  -- Output buffers do not alias input buffers or each other.
  (∀ ib ∈ inBufs, ∀ ob ∈ outBufs, ∀ id,
    ib.backing = .alloc id → ob.backing ≠ .alloc id) ∧
  (∀ (j₁ j₂ : Nat) (o₁ o₂ : BufferVal) (id : AllocId),
    j₁ ≠ j₂ → outBufs[j₁]? = some o₁ → outBufs[j₂]? = some o₂ →
    o₁.backing = .alloc id → o₂.backing ≠ .alloc id) ∧
  -- External buffer constraints hold under the top-level spec environment `ρ`.
  ∃ ρ : Env,
    buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok ρ ∧
    (∀ (i : Nat) (sym : Var) (bExpr : BufferExpr) (bVal : BufferVal),
      spec.inputs[i]? = some sym → spec.findBuffer? sym = some bExpr →
      inBufs[i]? = some bVal →
      SatisfiesBufferConstraint opEnv.exprFns ρ bExpr bVal false) ∧
    (∀ (j : Nat) (sym : Var) (bExpr : BufferExpr) (bVal : BufferVal),
      spec.outputs[j]? = some sym → spec.findBuffer? sym = some bExpr →
      outBufs[j]? = some bVal →
      SatisfiesBufferConstraint opEnv.exprFns ρ bExpr bVal true)

/-- Output equivalence: observing `outBufs` in final heap `h₁` matches the schedule-independent
    functional semantics `EvalFuncGraph` of `spec` on `inBufs` observed in initial heap `h₀`. -/
def OutputsMatchFunctional (opEnv : OpEnv) (spec : PipelineSpec)
    (argVals : List Int) (inBufs outBufs : List BufferVal) (h₀ h₁ : Heap) : Prop :=
  EvalFuncGraph opEnv spec argVals
    inBufs (inBufs.map (readMathBuf h₀))
    outBufs (outBufs.map (readMathBuf h₁))

/-- Heap frame condition:
    1. Every allocation in `h₀` outside `outBufs` is completely preserved in `h₁`.
    2. Every output buffer allocation remains live with unchanged metadata and preserves all
       cells outside its requested output domain. -/
def HeapFrame (outBufs : List BufferVal) (h₀ h₁ : Heap) : Prop :=
  Heap.SameOutside (outBufs.filterMap BufferVal.allocId?) h₀ h₁ ∧
  ∀ (ob : BufferVal) (id : AllocId) (a : Alloc),
    ob ∈ outBufs → ob.backing = .alloc id → h₀.get? id = some a →
    ∃ a' : Alloc,
      h₁.get? id = some a' ∧
      a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
      a'.storage = a.storage ∧ a'.alive = a.alive ∧
      ∀ key : Coord, ¬ CellInWrittenRegion outBufs id a.dims key →
        a'.cells key = a.cells key

/-- **Sequential Soundness Specification** for any candidate `build_pipeline` implementation:
    every succeeding sequential execution (`EvalPipeline ... (.ok st₁)`) of the compiled
    pipeline computes outputs matching `EvalFuncGraph` and preserves the heap frame. -/
def BuildPipelineSound (build : PipelineSpec → Except BuildError Pipeline) : Prop :=
  ∀ (spec : PipelineSpec) (pipe : Pipeline),
    spec.WellFormed →
    build spec = .ok pipe →
    ∀ (opEnv : OpEnv) (rtEnv : RuntimeOpEnv),
      rtEnv.Refines opEnv spec →
      ∀ (argVals : List Int) (inBufs outBufs : List BufferVal) (st₀ st₁ : RuntimeState),
        ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap →
        EvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁) →
        OutputsMatchFunctional opEnv spec argVals inBufs outBufs st₀.heap st₁.heap ∧
        HeapFrame outBufs st₀.heap st₁.heap

/-- Adjust an unsliced output dimension index `d` to account for `slices` (`unsliced_dim` in
    `slinky/builder/pipeline.cc`). -/
def unslicedDim (slices : List (Option Expr)) (d : Nat) : Nat :=
  (slices.zipIdx).foldl (fun od (s?, sliceD) =>
    if sliceD ≤ od && s?.isSome then od + 1 else od) d

mutual

def exprUsesVarPred (p : Var → Bool) : Expr → Bool
  | .var v => p v
  | .bufField _ _ => false
  | .const _ => false
  | .constBuf _ => false
  | .letE lets body => exprUsesVarPredLets p lets || exprUsesVarPred p body
  | .binOp _ a b => exprUsesVarPred p a || exprUsesVarPred p b
  | .not a => exprUsesVarPred p a
  | .select c t f => exprUsesVarPred p c || exprUsesVarPred p t || exprUsesVarPred p f
  | .intrinsic _ args => exprUsesVarPredOptList p args
  | .call _ args => exprUsesVarPredList p args

def exprUsesVarPredLets (p : Var → Bool) : List (Var × Expr) → Bool
  | [] => false
  | (_, e) :: rest => exprUsesVarPred p e || exprUsesVarPredLets p rest

def exprUsesVarPredOptList (p : Var → Bool) : List (Option Expr) → Bool
  | [] => false
  | none :: rest => exprUsesVarPredOptList p rest
  | some e :: rest => exprUsesVarPred p e || exprUsesVarPredOptList p rest

def exprUsesVarPredList (p : Var → Bool) : List Expr → Bool
  | [] => false
  | e :: rest => exprUsesVarPred p e || exprUsesVarPredList p rest

end

/-- Optional-endpoint interval union (bounding hull). -/
def optIntervalUnion (a b : Option Int × Option Int) : Option Int × Option Int :=
  let lo := match a.1, b.1 with
    | some x, some y => some (min x y)
    | _, _ => none
  let hi := match a.2, b.2 with
    | some x, some y => some (max x y)
    | _, _ => none
  (lo, hi)

/-- Optional-endpoint interval intersection. -/
def optIntervalIntersect (a b : Option Int × Option Int) : Option Int × Option Int :=
  let lo := match a.1, b.1 with
    | some x, some y => some (max x y)
    | some x, none => some x
    | none, some y => some y
    | none, none => none
  let hi := match a.2, b.2 with
    | some x, some y => some (min x y)
    | some x, none => some x
    | none, some y => some y
    | none, none => none
  (lo, hi)

/-- Syntactic endpoint containment `a ⊆ b` for optional-endpoint intervals (empty intervals are
    subsets of every interval). -/
def OptIntervalSubset (a b : Option Int × Option Int) : Prop :=
  (∃ lo hi, a.1 = some lo ∧ a.2 = some hi ∧ hi < lo) ∨
  ((∀ loB, b.1 = some loB → ∃ loA, a.1 = some loA ∧ loB ≤ loA) ∧
   (∀ hiB, b.2 = some hiB → ∃ hiA, a.2 = some hiA ∧ hiA ≤ hiB))

/-- Whether a concrete `BufferVal` covers an optional-endpoint interval on dimension `d`
    (always true if the interval is empty or dimension `d` is broadcast). -/
def BufferCoversOptInterval (b : BufferVal) (d : Nat) (oi : Option Int × Option Int) : Prop :=
  (∃ lo hi, oi.1 = some lo ∧ oi.2 = some hi ∧ hi < lo) ∨
  (b.dim d).stride = 0 ∨
  ((∀ lo, oi.1 = some lo → (b.dim d).min ≤ lo) ∧
   (∀ hi, oi.2 = some hi → hi ≤ (b.dim d).max))

/-- Canonical concrete interval arithmetic over `Expr` given a root pure environment `ρ` and
    dimension variable intervals `dimBounds`.
    When `e` does not depend on any variable in `dimBounds`, evaluates `e` directly as a point
    interval `[v, v]`; otherwise propagates interval bounds structurally. -/
def evalExprBounds (fnEnv : PureExprEnv) (ρ : Env)
    (dimBounds : Var → Option Interval) (e : Expr) :
    Except EvalError (Option Int × Option Int) :=
  if !exprUsesVarPred (fun v => (dimBounds v).isSome) e then do
    let v ← evalPureInt fnEnv ρ e
    .ok (some v, some v)
  else
    match e with
    | .const k => .ok (some k, some k)
    | .var v =>
      match dimBounds v with
      | some iv => .ok (some iv.min, some iv.max)
      | none => do
        let k ← evalPureInt fnEnv ρ (.var v)
        .ok (some k, some k)
    | .binOp .add a b => do
      let ia ← evalExprBounds fnEnv ρ dimBounds a
      let ib ← evalExprBounds fnEnv ρ dimBounds b
      .ok (ia.1.bind (fun x => ib.1.map (x + ·)), ia.2.bind (fun x => ib.2.map (x + ·)))
    | .binOp .sub a b => do
      let ia ← evalExprBounds fnEnv ρ dimBounds a
      let ib ← evalExprBounds fnEnv ρ dimBounds b
      .ok (ia.1.bind (fun x => ib.2.map (x - ·)), ia.2.bind (fun x => ib.1.map (x - ·)))
    | .binOp .min a b => do
      let ia ← evalExprBounds fnEnv ρ dimBounds a
      let ib ← evalExprBounds fnEnv ρ dimBounds b
      .ok (ia.1.bind (fun x => ib.1.map (min x ·)), ia.2.bind (fun x => ib.2.map (min x ·)))
    | .binOp .max a b => do
      let ia ← evalExprBounds fnEnv ρ dimBounds a
      let ib ← evalExprBounds fnEnv ρ dimBounds b
      .ok (ia.1.bind (fun x => ib.1.map (max x ·)), ia.2.bind (fun x => ib.2.map (max x ·)))
    | .binOp .mul a b => do
      let ia ← evalExprBounds fnEnv ρ dimBounds a
      let ib ← evalExprBounds fnEnv ρ dimBounds b
      match ia, ib with
      | (some a₁, some a₂), (some b₁, some b₂) =>
        let p₁ := a₁ * b₁; let p₂ := a₁ * b₂; let p₃ := a₂ * b₁; let p₄ := a₂ * b₂
        .ok (some (min (min p₁ p₂) (min p₃ p₄)), some (max (max p₁ p₂) (max p₃ p₄)))
      | _, _ => .ok (none, none)
    | .binOp .div a (.const c) => do
      if c > 0 then
        let ia ← evalExprBounds fnEnv ρ dimBounds a
        .ok (ia.1.map (slinkyDiv · c), ia.2.map (slinkyDiv · c))
      else
        .ok (none, none)
    | .binOp .mod _ (.const c) =>
      if c > 0 then .ok (some 0, some (c - 1)) else .ok (none, none)
    | .intrinsic .abs [some a] => do
      let ia ← evalExprBounds fnEnv ρ dimBounds a
      match ia with
      | (some lo, some hi) => .ok (some 0, some (max (-lo) hi))
      | _ => .ok (some 0, none)
    | .select _ t f => do
      let it ← evalExprBounds fnEnv ρ dimBounds t
      let if_ ← evalExprBounds fnEnv ρ dimBounds f
      .ok (optIntervalUnion it if_)
    | _ => .ok (none, none)

/-- Evaluate an `IntervalExpr` under concrete `dimBounds` via `evalExprBounds`. -/
def evalIntervalBounds (fnEnv : PureExprEnv) (ρ : Env)
    (dimBounds : Var → Option Interval) (iv : IntervalExpr) :
    Except EvalError (Option Int × Option Int) := do
  let lo? ← match iv.min with
    | some e => do let r ← evalExprBounds fnEnv ρ dimBounds e; .ok r.1
    | none => .ok none
  let hi? ← match iv.max with
    | some e => do let r ← evalExprBounds fnEnv ρ dimBounds e; .ok r.2
    | none => .ok none
  .ok (lo?, hi?)

/-- Build `dimBounds` mapping each output dimension symbol of `f` to its interval in `outBoxes`
    (accounting for `outputSlice` via `unslicedDim`, and unioning repeated dim variables). -/
def collectOutputDimBounds (f : Func) (slices : List (Option Expr)) (outBoxes : List Box) :
    Var → Option Interval :=
  (f.outputs.zip outBoxes).foldl (fun m (o, ob) =>
    (o.dims.zipIdx).foldl (fun m' (dv, d) =>
      let od := unslicedDim slices d
      match ob[od]? with
      | some iv =>
        let iv' := match m' dv with
          | some prev => Interval.union prev iv
          | none => iv
        fun v => if v == dv then some iv' else m' v
      | none => m') m) (fun _ => none)

/-- Evaluate the concrete required input box for edge `inp` of `f` given concrete output boxes
    `outBoxes`, intersecting with `inp.inputCrop` when present. -/
def evalFuncInputBounds (fnEnv : PureExprEnv) (ρ : Env) (f : Func) (inp : FuncInput)
    (outBoxes : List Box) : Except EvalError (List (Option Int × Option Int)) := do
  let dimBounds := collectOutputDimBounds f inp.outputSlice outBoxes
  (inp.bounds.zipIdx).mapM fun (ib, d) => do
    let base ← evalIntervalBounds fnEnv ρ dimBounds ib
    match inp.inputCrop[d]? with
    | some ic =>
      if ic.min.isSome || ic.max.isSome then do
        let cLo ← match ic.min with
          | some e => do let v ← evalPureInt fnEnv ρ e; .ok (some v)
          | none => .ok none
        let cHi ← match ic.max with
          | some e => do let v ← evalPureInt fnEnv ρ e; .ok (some v)
          | none => .ok none
        .ok (optIntervalIntersect base (cLo, cHi))
      else
        .ok base
    | none => .ok base

/-- Precondition asserting that caller inputs satisfy Slinky's declared-bounds contract and
    the functional graph evaluates cleanly to total values across all required regions:
    1. `EvalFuncGraph` holds under root `ρ` with a buffer valuation `valMap`.
    2. There exists a per-buffer concrete box assignment `reqBox : Var → Box` covering all
       external output domains, closed backward under declared `FuncInput.bounds` interval
       arithmetic (`evalFuncInputBounds`), and covered by the caller-supplied external input
       buffers (`BufferCoversOptInterval`).
    3. Every buffer's values in `valMap` are defined (`isSome`) throughout its required box
       (and external/constant/pad inputs for copy ops are initialized on their required regions).
    4. All pure expressions in `spec` evaluate cleanly: loop `step > 0`, loop `maxWorkers` is
       an integer, internal `elemSize ≥ 0`, `Func` scalars/crops/slices evaluate, and any custom
       internal buffer bounds evaluate and cover `reqBox`. -/
def FunctionalInputsSufficient (opEnv : OpEnv) (spec : PipelineSpec)
    (argVals : List Int) (inBufs outBufs : List BufferVal) (h₀ : Heap) : Prop :=
  ∃ (ρ : Env) (valMap : Var → Option MathBuf) (outMathBufs : List MathBuf) (reqBox : Var → Box),
    buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok ρ ∧
    EvalFuncGraph opEnv spec argVals
      inBufs (inBufs.map (readMathBuf h₀))
      outBufs outMathBufs ∧
    -- `valMap` is a witnessing functional valuation matching inputs, constants, funcs, and outputs.
    (∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib →
      valMap v = some (readMathBuf h₀ ib)) ∧
    (∀ (bExpr : BufferExpr) (cb : ConstBuffer),
      bExpr ∈ spec.buffers → bExpr.constant = some cb →
      valMap bExpr.sym = some (MathBuf.ofConst cb)) ∧
    (∀ f ∈ spec.funcs, FuncSatisfied opEnv ρ f valMap) ∧
    (∀ (j : Nat) (v : Var) (ob : BufferVal) (om : MathBuf),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → outMathBufs[j]? = some om →
      ∃ mb, valMap v = some mb ∧ MathBuf.AgreeOnDomain ob.dims mb om) ∧
    -- `reqBox` assigns a box of matching rank to every declared buffer and covers every
    -- external output domain.
    (∀ bExpr ∈ spec.buffers, (reqBox bExpr.sym).length = bExpr.dims.length) ∧
    (∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob →
      (reqBox v).length = ob.rank ∧
      ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
        OptIntervalSubset (some (ob.dim d).min, some (ob.dim d).max) (some iv.min, some iv.max)) ∧
    -- `reqBox` is closed backward under declared `FuncInput.bounds` interval arithmetic.
    (∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs,
      ∃ inOptBox,
        evalFuncInputBounds opEnv.exprFns ρ f inp (f.outputs.map fun o => reqBox o.buffer) =
          .ok inOptBox ∧
        ∀ (d : Nat) (oi : Option Int × Option Int) (iv : Interval),
          inOptBox[d]? = some oi → (reqBox inp.buffer)[d]? = some iv →
          OptIntervalSubset oi (some iv.min, some iv.max)) ∧
    -- External input buffers and constant buffers cover `reqBox`.
    (∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib →
      ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
        BufferCoversOptInterval ib d (some iv.min, some iv.max)) ∧
    (∀ (bExpr : BufferExpr) (cb : ConstBuffer),
      bExpr ∈ spec.buffers → bExpr.constant = some cb →
      ∀ (d : Nat) (iv : Interval), (reqBox bExpr.sym)[d]? = some iv →
        BufferCoversOptInterval (BufferVal.ofConst cb) d (some iv.min, some iv.max)) ∧
    -- Total definedness of `valMap` across every buffer's required box (and external outputs).
    (∀ (bExpr : BufferExpr), bExpr ∈ spec.buffers →
      ∃ mb, valMap bExpr.sym = some mb ∧
        ∀ c : Coord, Box.ContainsCoord (reqBox bExpr.sym) c →
          mb.ContainsCoord c ∧ (mb.data c).isSome) ∧
    (∀ (j : Nat) (ob : BufferVal) (om : MathBuf),
      outBufs[j]? = some ob → outMathBufs[j]? = some om →
      ∀ c : Coord, ob.ContainsCoord c → (om.data c).isSome) ∧
    -- Pure expressions in `spec` evaluate cleanly: internal `elemSize ≥ 0`, loop `step > 0`,
    -- loop `maxWorkers` integer, and copy crops/slices/padding well-defined.
    (∀ bExpr ∈ spec.buffers,
      bExpr.sym ∉ spec.inputs → bExpr.sym ∉ spec.outputs → bExpr.constant.isNone →
      ∃ sz : Int, evalPureInt opEnv.exprFns ρ bExpr.elemSize = .ok sz ∧ sz ≥ 0) ∧
    (∀ node ∈ spec.loops.loops,
      (∃ s : Int, evalPureInt opEnv.exprFns ρ node.step = .ok s ∧ s > 0) ∧
      (∃ mw : Int, evalPureInt opEnv.exprFns ρ node.maxWorkers = .ok mw)) ∧
    (∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
      (∀ inp ∈ f.inputs,
        (∃ b, evalPureBox opEnv.exprFns ρ inp.inputCrop = .ok b) ∧
        (∃ b, evalPureBox opEnv.exprFns ρ inp.outputCrop = .ok b) ∧
        (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt opEnv.exprFns ρ e = .ok v) ∧
        (∀ o ∈ f.outputs, ∀ c : Coord, Box.ContainsCoord (reqBox o.buffer) c →
          ∀ iv ∈ inp.bounds, ∀ e, iv.min = some e →
            ∃ v : Int, evalPureInt opEnv.exprFns
              (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) e = .ok v)) ∧
      (isPadded = true →
        ∀ o ∈ f.outputs, ∀ padInp, f.inputs[1]? = some padInp →
          ∀ (d : Nat) (ivO ivP : Interval),
            (reqBox o.buffer)[d]? = some ivO → (reqBox padInp.buffer)[d]? = some ivP →
            OptIntervalSubset (some ivO.min, some ivO.max) (some ivP.min, some ivP.max)))

/-- **Sequential Completeness / Progress Specification** for `build_pipeline`:
    whenever caller inputs satisfy external constraints and cover the declared required
    input domains (`FunctionalInputsSufficient`), the compiled pipeline succeeds with return
    code `0` (no spurious check failures or runtime errors) and produces outputs matching
    `EvalFuncGraph`. -/
def BuildPipelineComplete (build : PipelineSpec → Except BuildError Pipeline) : Prop :=
  ∀ (spec : PipelineSpec) (pipe : Pipeline),
    spec.WellFormed →
    build spec = .ok pipe →
    ∀ (opEnv : OpEnv) (rtEnv : RuntimeOpEnv),
      rtEnv.Refines opEnv spec →
      ∀ (argVals : List Int) (inBufs outBufs : List BufferVal) (st₀ : RuntimeState),
        ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap →
        FunctionalInputsSufficient opEnv spec argVals inBufs outBufs st₀.heap →
        ∃ st₁ : RuntimeState,
          EvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁) ∧
          OutputsMatchFunctional opEnv spec argVals inBufs outBufs st₀.heap st₁.heap ∧
          HeapFrame outBufs st₀.heap st₁.heap

/-- **Concurrent Soundness Specification** for `build_pipeline`:
    every terminating concurrent interleaving (`ConcEvalPipeline ... (.ok st₁)`) under
    parallel loops, `async`/`wait_for`, and semaphore synchronization computes the exact
    functional outputs of `spec` and preserves the heap frame. -/
def BuildPipelineConcSound (build : PipelineSpec → Except BuildError Pipeline) : Prop :=
  ∀ (spec : PipelineSpec) (pipe : Pipeline),
    spec.WellFormed →
    build spec = .ok pipe →
    ∀ (opEnv : OpEnv) (rtEnv : RuntimeOpEnv),
      rtEnv.Refines opEnv spec →
      ∀ (argVals : List Int) (inBufs outBufs : List BufferVal) (st₀ st₁ : RuntimeState),
        ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap →
        ConcEvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁) →
        OutputsMatchFunctional opEnv spec argVals inBufs outBufs st₀.heap st₁.heap ∧
        HeapFrame outBufs st₀.heap st₁.heap

end Slinky
