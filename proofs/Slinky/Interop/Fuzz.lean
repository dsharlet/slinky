/-
Deterministic randomized DAG & schedule generator for C++ ↔ Lean differential fuzzing.

Generates well-formed `DiffCase` instances across 10 DAG families:
1. 1D elementwise chains (with in-place reuse, root lets, serial/parallel tiling)
2. 2D scale-bias chains (nested 2D loops, hoisted 1D producer placement)
3. 1D/2D diamond DAGs (`bin_add` / `bin_mul`, varied `place`/`store`)
4. 1D sliding stencils (`add1 → stencil3_1d`, folded ring storage, serial & parallel)
5. 2D sliding stencils (`add1 → sum3x3`, constant & symbolic step sizes, serial & parallel)
6. Multi-output `split2` + binary recombine
7. Padded copies (scalar constant pad & external pad buffer, optional `inputCrop`)
8. `makeConcat` with internal producers (backward concat aliasing)
9. `makeStack` with internal producers (backward stack aliasing)
10. Shifted / transposed copies and 1D resample (`upsample2_1d` / `downsample2_1d`)
-/

module

public import Slinky.Interop.Json
public import Slinky.Interop.OpCatalog

@[expose] public section

namespace Slinky.Interop

open Slinky

/-! ### 1. Deterministic SplitMix64 PRNG -/

structure Rng where
  state : UInt64
  deriving Repr, Inhabited

namespace Rng

def next (r : Rng) : UInt64 × Rng :=
  let s := r.state + 0x9e3779b97f4a7c15
  let z := (s ^^^ (s >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  (z ^^^ (z >>> 31), ⟨s⟩)

def nextNat (r : Rng) (bound : Nat) : Nat × Rng :=
  if bound == 0 then (0, r)
  else
    let (v, r') := r.next
    ((v % bound.toUInt64).toNat, r')

def nextIntRange (r : Rng) (lo hi : Int) : Int × Rng :=
  if hi ≤ lo then (lo, r)
  else
    let span := (hi - lo + 1).toNat
    let (off, r') := r.nextNat span
    (lo + off, r')

def nextBool (r : Rng) : Bool × Rng :=
  let (n, r') := r.nextNat 2
  (n == 1, r')

end Rng

/-! ### 2. Concrete Buffer & Layout Helpers -/

/-- Build contiguous row-major `DimVal` descriptors for 32-bit integer buffers (`elemSize = 4`). -/
def makeContigDims (bounds : List (Int × Int)) (elemSize : Int := 4) : List DimVal :=
  let rec go (stride : Int) : List (Int × Int) → List DimVal
    | [] => []
    | (lo, hi) :: rest =>
      let ext := if hi ≥ lo then hi - lo + 1 else 0
      ⟨lo, hi, stride, DimVal.unfolded⟩ :: go (stride * ext) rest
  go elemSize bounds

/-- Populate a `ConcreteBuf` with deterministic small integers (preventing 32-bit overflow). -/
def fillConcreteBuf (bounds : List (Int × Int)) (r : Rng) (elemSize : Int := 4) :
    ConcreteBuf × Rng :=
  let dims := makeContigDims bounds elemSize
  let coords := Box.allCoords (dims.map DimVal.bounds)
  let (entries, r') := coords.foldl (fun (acc, rng) c =>
    let (v, rng') := rng.nextIntRange (-8) 8
    (acc ++ [(c, v)], rng')) ([], r)
  ({ elemSize, dims, entries }, r')

def emptyConcreteBuf (bounds : List (Int × Int)) (elemSize : Int := 4) : ConcreteBuf :=
  { elemSize, dims := makeContigDims bounds elemSize, entries := [] }

def randOptions (r : Rng) : BuildOptions × Rng :=
  let (noChecks, r1) := r.nextBool
  let (noAlias, r2) := r1.nextBool
  ({ noChecks, noAliasBuffers := noAlias, trace := false }, r2)

def randWorkers (r : Rng) : Expr × Bool × Rng :=
  let (par, r1) := r.nextBool
  if par then (Stmt.loopParallel, true, r1) else (Stmt.loopSerial, false, r1)

def callFunc (id : Nat) (op : OpId) (ins : List FuncInput) (outs : List FuncOutput)
    (scalars : List Expr := []) (allowInPlace : Nat := 0) (minRank : Option Nat := none) : Func :=
  { id := ⟨id⟩
    kind := .call op scalars { allowInPlace, minRank, name := opIdToName op }
    inputs := ins
    outputs := outs }

/-! ### 3. Ten Randomized DAG Families -/

/-- Family 0: 1D elementwise chain (2–3 ops, optional `add_scalar` with root let, in-place). -/
def genElem1D (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (lo, r1) := r.nextIntRange (-3) 3
  let (ext, r2) := r1.nextIntRange 3 12
  let hi := lo + ext - 1
  let (step, r3) := r2.nextIntRange 1 4
  let (mw, isPar, r4) := randWorkers r3
  let (useInPlace, r5) := r4.nextBool
  let (useScalarArg, r6) := r5.nextBool
  let (opts, r7) := randOptions r6
  let (inBuf, r8) := fillConcreteBuf [(lo, hi)] r7
  let (kVal, r9) := r8.nextIntRange (-5) 5
  let outBuf := emptyConcreteBuf [(lo, hi)]
  let vIn : Var := ⟨0⟩; let vMid : Var := ⟨1⟩; let vOut : Var := ⟨2⟩
  let vX : Var := ⟨3⟩; let vArg : Var := ⟨4⟩; let vLet : Var := ⟨5⟩
  let ip := if useInPlace then 1 else 0
  let f0 := callFunc 0 opMul2 [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vMid, dims := [vX] }] [] ip
  let f1 :=
    if useScalarArg then
      callFunc 1 opAddScalar [{ buffer := vMid, bounds := [IntervalExpr.point (.var vX)] }]
        [{ buffer := vOut, dims := [vX] }] [.var vLet] ip
    else
      callFunc 1 opAdd1 [{ buffer := vMid, bounds := [IntervalExpr.point (.var vX)] }]
        [{ buffer := vOut, dims := [vX] }] [] ip
  let (lx, nest0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const step) mw
  let nest := nest0.place vMid lx
  let spec : PipelineSpec :=
    { args := if useScalarArg then [vArg] else []
      inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vMid 1 (.const 4), BufferExpr.make vOut 1 (.const 4)]
      funcs := [f0, f1]
      loops := nest
      lets := if useScalarArg then [(vLet, .add (.var vArg) (.const 2))] else []
      options := opts }
  ({ name := s!"fuzz_{idx}_elem1d", spec, args := if useScalarArg then [kVal] else [],
     inBufs := [inBuf], outBufs := [outBuf], checkConcurrent := isPar && !opts.noChecks }, r9)

/-- Family 1: 2D scale-bias with 1D hoisted producer and nested 2D LoopNest. -/
def genScaleBias2D (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (lo0, r1) := r.nextIntRange (-2) 2
  let (lo1, r2) := r1.nextIntRange (-2) 2
  let (ext0, r3) := r2.nextIntRange 3 6
  let (ext1, r4) := r3.nextIntRange 3 6
  let (st0, r5) := r4.nextIntRange 1 3
  let (st1, r6) := r5.nextIntRange 1 3
  let (mw, isPar, r7) := randWorkers r6
  let (scaleVal, r8) := r7.nextIntRange (-3) 4
  let (opts, r9) := randOptions r8
  let (xBuf, r10) := fillConcreteBuf [(lo0, lo0 + ext0 - 1), (lo1, lo1 + ext1 - 1)] r9
  let (bBuf, r11) := fillConcreteBuf [(lo0, lo0 + ext0 - 1)] r10
  let outBuf := emptyConcreteBuf [(lo0, lo0 + ext0 - 1), (lo1, lo1 + ext1 - 1)]
  let vXBuf : Var := ⟨0⟩; let vB : Var := ⟨1⟩; let vB2 : Var := ⟨2⟩
  let vMid : Var := ⟨3⟩; let vOut : Var := ⟨4⟩
  let vD0 : Var := ⟨5⟩; let vD1 : Var := ⟨6⟩; let vScale : Var := ⟨7⟩
  let fB := callFunc 0 opMul2 [{ buffer := vB, bounds := [IntervalExpr.point (.var vD0)] }]
    [{ buffer := vB2, dims := [vD0] }]
  let fS := callFunc 1 opScaleBias
    [{ buffer := vXBuf, bounds := [IntervalExpr.point (.var vD0), IntervalExpr.point (.var vD1)] },
     { buffer := vB2, bounds := [IntervalExpr.point (.var vD0)] }]
    [{ buffer := vMid, dims := [vD0, vD1] }] [.var vScale]
  let fO := callFunc 2 opAdd1
    [{ buffer := vMid, bounds := [IntervalExpr.point (.var vD0), IntervalExpr.point (.var vD1)] }]
    [{ buffer := vOut, dims := [vD0, vD1] }] [] 1
  let (l0, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vD0⟩] (.const st0) mw
  let (_, n1) := n0.addLoop l0 [⟨vOut, vD1⟩] (.const st1) Stmt.loopSerial
  let nest := n1.place vB2 l0
  let spec : PipelineSpec :=
    { args := [vScale], inputs := [vXBuf, vB], outputs := [vOut]
      buffers := [BufferExpr.make vXBuf 2 (.const 4), BufferExpr.make vB 1 (.const 4),
                  BufferExpr.make vB2 1 (.const 4), BufferExpr.make vMid 2 (.const 4),
                  BufferExpr.make vOut 2 (.const 4)]
      funcs := [fB, fS, fO], loops := nest, options := opts }
  ({ name := s!"fuzz_{idx}_scale_bias2d", spec, args := [scaleVal],
     inBufs := [xBuf, bBuf], outBufs := [outBuf], checkConcurrent := isPar && !opts.noChecks }, r11)

/-- Family 2: Diamond DAG (`in → a, b → bin_add / bin_mul → out`). -/
def genDiamond (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (is2D, r1) := r.nextBool
  let (useMul, r2) := r1.nextBool
  let (placeAOuter, r3) := r2.nextBool
  let (mw, isPar, r4) := randWorkers r3
  let (opts, r5) := randOptions r4
  let (lo0, r6) := r5.nextIntRange (-2) 2
  let (ext0, r7) := r6.nextIntRange 3 7
  let (st0, r8) := r7.nextIntRange 1 3
  let vIn : Var := ⟨0⟩; let vA : Var := ⟨1⟩; let vB : Var := ⟨2⟩; let vOut : Var := ⟨3⟩
  let vX : Var := ⟨4⟩; let vY : Var := ⟨5⟩
  let binOp := if useMul then opBinMul else opBinAdd
  if is2D then
    let (lo1, r9) := r8.nextIntRange (-1) 2
    let (ext1, r10) := r9.nextIntRange 3 5
    let (inBuf, r11) := fillConcreteBuf [(lo0, lo0 + ext0 - 1), (lo1, lo1 + ext1 - 1)] r10
    let outBuf := emptyConcreteBuf [(lo0, lo0 + ext0 - 1), (lo1, lo1 + ext1 - 1)]
    let pts := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)]
    let fA := callFunc 0 opAdd1 [{ buffer := vIn, bounds := pts }] [{ buffer := vA, dims := [vX, vY] }]
    let fB := callFunc 1 opMul2 [{ buffer := vIn, bounds := pts }] [{ buffer := vB, dims := [vX, vY] }]
    let fO := callFunc 2 binOp [{ buffer := vA, bounds := pts }, { buffer := vB, bounds := pts }]
      [{ buffer := vOut, dims := [vX, vY] }]
    let (ly, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vY⟩] (.const st0) mw
    let nest := if placeAOuter then n0.place vA LoopNest.root else n0.place vA ly
    let spec : PipelineSpec :=
      { inputs := [vIn], outputs := [vOut]
        buffers := [BufferExpr.make vIn 2 (.const 4), BufferExpr.make vA 2 (.const 4),
                    BufferExpr.make vB 2 (.const 4), BufferExpr.make vOut 2 (.const 4)]
        funcs := [fA, fB, fO], loops := nest, options := opts }
    ({ name := s!"fuzz_{idx}_diamond2d", spec, inBufs := [inBuf], outBufs := [outBuf],
       checkConcurrent := isPar && !opts.noChecks }, r11)
  else
    let (inBuf, r9) := fillConcreteBuf [(lo0, lo0 + ext0 - 1)] r8
    let outBuf := emptyConcreteBuf [(lo0, lo0 + ext0 - 1)]
    let pts := [IntervalExpr.point (.var vX)]
    let fA := callFunc 0 opAdd1 [{ buffer := vIn, bounds := pts }] [{ buffer := vA, dims := [vX] }]
    let fB := callFunc 1 opNeg [{ buffer := vIn, bounds := pts }] [{ buffer := vB, dims := [vX] }]
    let fO := callFunc 2 binOp [{ buffer := vA, bounds := pts }, { buffer := vB, bounds := pts }]
      [{ buffer := vOut, dims := [vX] }]
    let (lx, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const st0) mw
    let nest := if placeAOuter then n0.place vA LoopNest.root else n0.place vA lx
    let spec : PipelineSpec :=
      { inputs := [vIn], outputs := [vOut]
        buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vA 1 (.const 4),
                    BufferExpr.make vB 1 (.const 4), BufferExpr.make vOut 1 (.const 4)]
        funcs := [fA, fB, fO], loops := nest, options := opts }
    ({ name := s!"fuzz_{idx}_diamond1d", spec, inBufs := [inBuf], outBufs := [outBuf],
       checkConcurrent := isPar && !opts.noChecks }, r9)

/-- Family 3: 1D sliding stencil (`add1 → stencil3_1d`) with folded storage & serial/parallel loop. -/
def genStencil1D (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (lo, r1) := r.nextIntRange (-2) 3
  let (ext, r2) := r1.nextIntRange 4 12
  let hi := lo + ext - 1
  let (step, r3) := r2.nextIntRange 1 3
  let (mw, isPar, r4) := randWorkers r3
  let (storeRoot, r5) := r4.nextBool
  let (opts, r6) := randOptions r5
  let (inBuf, r7) := fillConcreteBuf [(lo - 1, hi + 1)] r6
  let outBuf := emptyConcreteBuf [(lo, hi)]
  let vIn : Var := ⟨0⟩; let vMid : Var := ⟨1⟩; let vOut : Var := ⟨2⟩; let vX : Var := ⟨3⟩
  let f0 := callFunc 0 opAdd1 [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vMid, dims := [vX] }]
  let f1 := callFunc 1 opStencil3_1D
    [{ buffer := vMid, bounds := [IntervalExpr.bounds (.sub (.var vX) (.const 1)) (.add (.var vX) (.const 1))] }]
    [{ buffer := vOut, dims := [vX] }]
  let (lx, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const step) mw
  let n1 := n0.place vMid lx
  let nest := if storeRoot then n1.store vMid LoopNest.root else n1
  let spec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vMid 1 (.const 4), BufferExpr.make vOut 1 (.const 4)]
      funcs := [f0, f1], loops := nest, options := opts }
  ({ name := s!"fuzz_{idx}_stencil1d", spec, inBufs := [inBuf], outBufs := [outBuf],
     checkConcurrent := isPar && !opts.noChecks }, r7)

/-- Family 4: 2D sliding stencil (`add1 → sum3x3`) with constant or symbolic step. -/
def genStencil2D (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (lo0, r1) := r.nextIntRange (-1) 2
  let (lo1, r2) := r1.nextIntRange (-1) 2
  let (ext0, r3) := r2.nextIntRange 3 6
  let (ext1, r4) := r3.nextIntRange 3 7
  let (step, r5) := r4.nextIntRange 1 3
  let (symStep, r6) := r5.nextBool
  let (mw, isPar, r7) := if symStep then (Stmt.loopSerial, false, r6) else randWorkers r6
  let (opts, r8) := randOptions r7
  let (inBuf, r9) := fillConcreteBuf [(lo0 - 1, lo0 + ext0), (lo1 - 1, lo1 + ext1)] r8
  let outBuf := emptyConcreteBuf [(lo0, lo0 + ext0 - 1), (lo1, lo1 + ext1 - 1)]
  let vIn : Var := ⟨0⟩; let vMid : Var := ⟨1⟩; let vOut : Var := ⟨2⟩
  let vX : Var := ⟨3⟩; let vY : Var := ⟨4⟩; let vStep : Var := ⟨5⟩
  let f0 := callFunc 0 opAdd1
    [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
    [{ buffer := vMid, dims := [vX, vY] }]
  let f1 := callFunc 1 opSum3x3
    [{ buffer := vMid, bounds := [
        IntervalExpr.bounds (.sub (.var vX) (.const 1)) (.add (.var vX) (.const 1)),
        IntervalExpr.bounds (.sub (.var vY) (.const 1)) (.add (.var vY) (.const 1))] }]
    [{ buffer := vOut, dims := [vX, vY] }]
  let stepE := if symStep then Expr.var vStep else Expr.const step
  let (ly, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vY⟩] stepE mw
  let nest := (n0.place vMid ly).store vMid LoopNest.root
  let spec : PipelineSpec :=
    { args := if symStep then [vStep] else []
      inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 2 (.const 4), BufferExpr.make vMid 2 (.const 4), BufferExpr.make vOut 2 (.const 4)]
      funcs := [f0, f1], loops := nest, options := opts }
  ({ name := s!"fuzz_{idx}_stencil2d", spec, args := if symStep then [step] else [],
     inBufs := [inBuf], outBufs := [outBuf], checkConcurrent := isPar && !opts.noChecks }, r9)

/-- Family 5: Multi-output `split2` + `bin_add` consumer (tests multi-output sliding guards). -/
def genMultiOut (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (lo, r1) := r.nextIntRange (-2) 2
  let (ext, r2) := r1.nextIntRange 4 9
  let (step, r3) := r2.nextIntRange 1 3
  let (mw, isPar, r4) := randWorkers r3
  let (opts, r5) := randOptions r4
  let (inBuf, r6) := fillConcreteBuf [(lo - 1, lo + ext)] r5
  let outBuf := emptyConcreteBuf [(lo, lo + ext - 1)]
  let vIn : Var := ⟨0⟩; let vA : Var := ⟨1⟩; let vB : Var := ⟨2⟩
  let vS : Var := ⟨3⟩; let vOut : Var := ⟨4⟩; let vX : Var := ⟨5⟩
  let fSplit := callFunc 0 opSplit2 [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vA, dims := [vX] }, { buffer := vB, dims := [vX] }]
  let fSten := callFunc 1 opStencil3_1D
    [{ buffer := vA, bounds := [IntervalExpr.bounds (.sub (.var vX) (.const 1)) (.add (.var vX) (.const 1))] }]
    [{ buffer := vS, dims := [vX] }]
  let fComb := callFunc 2 opBinAdd
    [{ buffer := vS, bounds := [IntervalExpr.point (.var vX)] },
     { buffer := vB, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vOut, dims := [vX] }]
  let (lx, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const step) mw
  let nest := ((n0.place vA lx).store vA LoopNest.root).store vB LoopNest.root
  let spec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vA 1 (.const 4),
                  BufferExpr.make vB 1 (.const 4), BufferExpr.make vS 1 (.const 4),
                  BufferExpr.make vOut 1 (.const 4)]
      funcs := [fSplit, fSten, fComb], loops := nest, options := opts }
  ({ name := s!"fuzz_{idx}_multi_out", spec, inBufs := [inBuf], outBufs := [outBuf],
     checkConcurrent := isPar && !opts.noChecks }, r6)

/-- Family 6: Padded copy (constant scalar pad + `inputCrop`) followed by consumer. -/
def genPaddedCopy (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (lo, r1) := r.nextIntRange 0 2
  let (ext, r2) := r1.nextIntRange 4 10
  let hi := lo + ext - 1
  let (padVal, r3) := r2.nextIntRange (-7) 7
  let (step, r4) := r3.nextIntRange 1 3
  let (useInternalSrc, r5) := r4.nextBool
  let (opts, r6) := randOptions r5
  let (inBuf, r7) := fillConcreteBuf [(lo, hi)] r6
  let outBuf := emptyConcreteBuf [(lo, hi)]
  let vIn : Var := ⟨0⟩; let vSrc : Var := ⟨1⟩; let vPad : Var := ⟨2⟩
  let vPadded : Var := ⟨3⟩; let vOut : Var := ⟨4⟩; let vX : Var := ⟨5⟩
  let copySrcSym := if useInternalSrc then vSrc else vIn
  let fPre := callFunc 0 opAdd1 [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vSrc, dims := [vX] }]
  let fPad := Func.makePaddedCopy ⟨1⟩
    { buffer := copySrcSym
      bounds := [IntervalExpr.point (.var vX)]
      inputCrop := if useInternalSrc then [IntervalExpr.bounds (.const lo) (.const hi)] else [] }
    { buffer := vPadded, dims := [vX] }
    { buffer := vPad, bounds := [] }
  let fOut := callFunc 2 opStencil3_1D
    [{ buffer := vPadded, bounds := [IntervalExpr.bounds (.sub (.var vX) (.const 1)) (.add (.var vX) (.const 1))] }]
    [{ buffer := vOut, dims := [vX] }]
  let (lx, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const step) Stmt.loopSerial
  let nest := n0.place vPadded lx
  let bufs :=
    (if useInternalSrc then [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vSrc 1 (.const 4)]
     else [BufferExpr.make vIn 1 (.const 4)]) ++
    [BufferExpr.makeScalar vPad 4 padVal, BufferExpr.make vPadded 1 (.const 4), BufferExpr.make vOut 1 (.const 4)]
  let funcs := (if useInternalSrc then [fPre] else []) ++ [fPad, fOut]
  let effOpts := if useInternalSrc then opts else { opts with noChecks := true }
  let spec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut], buffers := bufs, funcs, loops := nest, options := effOpts }
  ({ name := s!"fuzz_{idx}_padded_copy", spec, inBufs := [inBuf], outBufs := [outBuf] }, r7)

/-- Family 7: `makeConcat` of 2 internal producers (tests backward concat aliasing). -/
def genConcat (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (ext0, r1) := r.nextIntRange 2 6
  let (ext1, r2) := r1.nextIntRange 2 6
  let (opts, r3) := randOptions r2
  let (in0, r4) := fillConcreteBuf [(0, ext0 - 1)] r3
  let (in1, r5) := fillConcreteBuf [(0, ext1 - 1)] r4
  let outBuf := emptyConcreteBuf [(0, ext0 + ext1 - 1)]
  let vIn0 : Var := ⟨0⟩; let vIn1 : Var := ⟨1⟩
  let vP0 : Var := ⟨2⟩; let vP1 : Var := ⟨3⟩; let vOut : Var := ⟨4⟩; let vX : Var := ⟨5⟩
  let f0 := callFunc 0 opAdd1 [{ buffer := vIn0, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vP0, dims := [vX] }]
  let f1 := callFunc 1 opMul2 [{ buffer := vIn1, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vP1, dims := [vX] }]
  let fCat := Func.makeConcat ⟨2⟩ [vP0, vP1] { buffer := vOut, dims := [vX] } 0
    [.const 0, .const ext0, .const (ext0 + ext1)]
  let spec : PipelineSpec :=
    { inputs := [vIn0, vIn1], outputs := [vOut]
      buffers := [BufferExpr.make vIn0 1 (.const 4), BufferExpr.make vIn1 1 (.const 4),
                  BufferExpr.make vP0 1 (.const 4), BufferExpr.make vP1 1 (.const 4),
                  BufferExpr.make vOut 1 (.const 4)]
      funcs := [f0, f1, fCat], options := opts }
  ({ name := s!"fuzz_{idx}_concat", spec, inBufs := [in0, in1], outBufs := [outBuf] }, r5)

/-- Family 8: `makeStack` of 2 internal 1D producers into a 2D output. -/
def genStack (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (ext, r1) := r.nextIntRange 3 7
  let (stackDim, r2) := r1.nextNat 2
  let (opts, r3) := randOptions r2
  let (in0, r4) := fillConcreteBuf [(0, ext - 1)] r3
  let (in1, r5) := fillConcreteBuf [(0, ext - 1)] r4
  let outBounds := if stackDim == 0 then [(0, 1), (0, ext - 1)] else [(0, ext - 1), (0, 1)]
  let outBuf := emptyConcreteBuf outBounds
  let vIn0 : Var := ⟨0⟩; let vIn1 : Var := ⟨1⟩
  let vP0 : Var := ⟨2⟩; let vP1 : Var := ⟨3⟩; let vOut : Var := ⟨4⟩
  let vX : Var := ⟨5⟩; let vY : Var := ⟨6⟩
  let f0 := callFunc 0 opAdd1 [{ buffer := vIn0, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vP0, dims := [vX] }]
  let f1 := callFunc 1 opNeg [{ buffer := vIn1, bounds := [IntervalExpr.point (.var vX)] }]
    [{ buffer := vP1, dims := [vX] }]
  let fStk := Func.makeStack ⟨2⟩ [(vP0, 1), (vP1, 1)] { buffer := vOut, dims := [vX, vY] } stackDim
  let spec : PipelineSpec :=
    { inputs := [vIn0, vIn1], outputs := [vOut]
      buffers := [BufferExpr.make vIn0 1 (.const 4), BufferExpr.make vIn1 1 (.const 4),
                  BufferExpr.make vP0 1 (.const 4), BufferExpr.make vP1 1 (.const 4),
                  BufferExpr.make vOut 2 (.const 4)]
      funcs := [f0, f1, fStk], options := opts }
  ({ name := s!"fuzz_{idx}_stack", spec, inBufs := [in0, in1], outBufs := [outBuf] }, r5)

/-- Family 9: Shifted copy / 2D transpose copy / 1D resample (`upsample2_1d` / `downsample2_1d`). -/
def genCopyOrResample (idx : Nat) (r : Rng) : DiffCase × Rng :=
  let (variant, r1) := r.nextNat 3
  let (opts, r2) := randOptions r1
  if variant == 0 then
    -- 2D transpose copy followed by add1
    let (ext0, r3) := r2.nextIntRange 2 5
    let (ext1, r4) := r3.nextIntRange 2 5
    let (inBuf, r5) := fillConcreteBuf [(0, ext0 - 1), (0, ext1 - 1)] r4
    let outBuf := emptyConcreteBuf [(0, ext1 - 1), (0, ext0 - 1)]
    let vIn : Var := ⟨0⟩; let vTr : Var := ⟨1⟩; let vOut : Var := ⟨2⟩
    let vX : Var := ⟨3⟩; let vY : Var := ⟨4⟩
    let fTr := Func.makeCopy ⟨0⟩
      { buffer := vIn, bounds := [IntervalExpr.point (.var vY), IntervalExpr.point (.var vX)] }
      { buffer := vTr, dims := [vX, vY] }
    let fOut := callFunc 1 opAdd1
      [{ buffer := vTr, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
      [{ buffer := vOut, dims := [vX, vY] }]
    let spec : PipelineSpec :=
      { inputs := [vIn], outputs := [vOut]
        buffers := [BufferExpr.make vIn 2 (.const 4), BufferExpr.make vTr 2 (.const 4), BufferExpr.make vOut 2 (.const 4)]
        funcs := [fTr, fOut], options := opts }
    ({ name := s!"fuzz_{idx}_transpose", spec, inBufs := [inBuf], outBufs := [outBuf] }, r5)
  else if variant == 1 then
    -- Shifted 1D copy + add1
    let (shift, r3) := r2.nextIntRange (-3) 3
    let (ext, r4) := r3.nextIntRange 4 10
    let (inBuf, r5) := fillConcreteBuf [(shift, shift + ext - 1)] r4
    let outBuf := emptyConcreteBuf [(0, ext - 1)]
    let vIn : Var := ⟨0⟩; let vSh : Var := ⟨1⟩; let vOut : Var := ⟨2⟩; let vX : Var := ⟨3⟩
    let fSh := Func.makeCopy ⟨0⟩
      { buffer := vIn, bounds := [IntervalExpr.point (.add (.var vX) (.const shift))] }
      { buffer := vSh, dims := [vX] }
    let fOut := callFunc 1 opMul2
      [{ buffer := vSh, bounds := [IntervalExpr.point (.var vX)] }]
      [{ buffer := vOut, dims := [vX] }]
    let spec : PipelineSpec :=
      { inputs := [vIn], outputs := [vOut]
        buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vSh 1 (.const 4), BufferExpr.make vOut 1 (.const 4)]
        funcs := [fSh, fOut], options := opts }
    ({ name := s!"fuzz_{idx}_shift_copy", spec, inBufs := [inBuf], outBufs := [outBuf] }, r5)
  else
    -- 1D upsample2 → add1 → downsample2 chain
    let (ext, r3) := r2.nextIntRange 3 7
    let (step, r4) := r3.nextIntRange 1 3
    let (inBuf, r5) := fillConcreteBuf [(0, ext - 1)] r4
    let outBuf := emptyConcreteBuf [(0, ext - 1)]
    let vIn : Var := ⟨0⟩; let vUp : Var := ⟨1⟩; let vMid : Var := ⟨2⟩
    let vOut : Var := ⟨3⟩; let vX : Var := ⟨4⟩
    let fUp := callFunc 0 opUpsample2_1D
      [{ buffer := vIn, bounds := [IntervalExpr.point (.div (.var vX) (.const 2))] }]
      [{ buffer := vUp, dims := [vX] }]
    let fMid := callFunc 1 opAdd1
      [{ buffer := vUp, bounds := [IntervalExpr.point (.var vX)] }]
      [{ buffer := vMid, dims := [vX] }]
    let fDn := callFunc 2 opDownsample2_1D
      [{ buffer := vMid, bounds := [IntervalExpr.bounds (.mul (.const 2) (.var vX))
                                                        (.add (.mul (.const 2) (.var vX)) (.const 1))] }]
      [{ buffer := vOut, dims := [vX] }]
    let (lx, n0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const step) Stmt.loopSerial
    let nest := (n0.place vUp lx).place vMid lx
    let spec : PipelineSpec :=
      { inputs := [vIn], outputs := [vOut]
        buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vUp 1 (.const 4),
                    BufferExpr.make vMid 1 (.const 4), BufferExpr.make vOut 1 (.const 4)]
        funcs := [fUp, fMid, fDn], loops := nest, options := opts }
    ({ name := s!"fuzz_{idx}_resample1d", spec, inBufs := [inBuf], outBufs := [outBuf] }, r5)

/-- Generate `count` deterministic fuzz `DiffCase`s starting from `seed`. -/
def generateFuzzCases (seed : UInt64) (count : Nat) : List DiffCase :=
  let rec go (rem idx : Nat) (r : Rng) (acc : List DiffCase) : List DiffCase :=
    match rem with
    | 0 => acc.reverse
    | rem' + 1 =>
      let (fam, r1) := r.nextNat 10
      let (dc, r2) :=
        match fam with
        | 0 => genElem1D idx r1
        | 1 => genScaleBias2D idx r1
        | 2 => genDiamond idx r1
        | 3 => genStencil1D idx r1
        | 4 => genStencil2D idx r1
        | 5 => genMultiOut idx r1
        | 6 => genPaddedCopy idx r1
        | 7 => genConcat idx r1
        | 8 => genStack idx r1
        | _ => genCopyOrResample idx r1
      go rem' (idx + 1) r2 (dc :: acc)
  go count 0 ⟨seed⟩ []

end Slinky.Interop
