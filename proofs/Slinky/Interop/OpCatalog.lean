/-
Shared named operator catalog for C++ ↔ Lean differential testing.

Every operator in the catalog has:
- A stable `(opId, name)` pair shared verbatim with `proofs/diff_test/op_catalog.h`.
- A pure functional `OpSpec` (for `evalFuncGraphOrdered`).
- A matching imperative `RuntimeCallback` (for `execPipeline` / `ConcStep`), supporting
  both Lean-compiled pipelines and C++-emitted `Stmt` ASTs (including lowered `"copy"` calls
  and translation of C++'s `"init_semaphores"` call into Lean semaphore-init loops).
-/

module

public import Slinky.Input.Semantics
public import Slinky.Output.Semantics

@[expose] public section

namespace Slinky.Interop

open Slinky

/-! ### 1. Stable Op IDs -/

def opAdd1          : OpId := ⟨1⟩
def opMul2          : OpId := ⟨2⟩
def opNeg           : OpId := ⟨3⟩
def opBinAdd        : OpId := ⟨4⟩
def opBinMul        : OpId := ⟨5⟩
def opStencil3_1D   : OpId := ⟨6⟩
def opSum3x3        : OpId := ⟨7⟩
def opAddScalar     : OpId := ⟨8⟩
def opScaleBias     : OpId := ⟨9⟩
def opSplit2        : OpId := ⟨10⟩
def opUpsample2_1D  : OpId := ⟨11⟩
def opDownsample2_1D : OpId := ⟨12⟩
def opCopy          : OpId := ⟨100⟩
def opInitSemaphores : OpId := ⟨101⟩

def opNameToId? : String → Option OpId
  | "add1"            => some opAdd1
  | "mul2"            => some opMul2
  | "neg"             => some opNeg
  | "bin_add"         => some opBinAdd
  | "bin_mul"         => some opBinMul
  | "stencil3_1d"     => some opStencil3_1D
  | "sum3x3"          => some opSum3x3
  | "add_scalar"      => some opAddScalar
  | "scale_bias"      => some opScaleBias
  | "split2"          => some opSplit2
  | "upsample2_1d"    => some opUpsample2_1D
  | "downsample2_1d"  => some opDownsample2_1D
  | "copy"            => some opCopy
  | "init_semaphores" => some opInitSemaphores
  | _                 => none

def opIdToName : OpId → String
  | ⟨1⟩   => "add1"
  | ⟨2⟩   => "mul2"
  | ⟨3⟩   => "neg"
  | ⟨4⟩   => "bin_add"
  | ⟨5⟩   => "bin_mul"
  | ⟨6⟩   => "stencil3_1d"
  | ⟨7⟩   => "sum3x3"
  | ⟨8⟩   => "add_scalar"
  | ⟨9⟩   => "scale_bias"
  | ⟨10⟩  => "split2"
  | ⟨11⟩  => "upsample2_1d"
  | ⟨12⟩  => "downsample2_1d"
  | ⟨100⟩ => "copy"
  | ⟨101⟩ => "init_semaphores"
  | ⟨n⟩   => s!"op_{n}"

/-! ### 2. Functional `OpSpec` Implementations -/

def unarySpec (f : Int → Int) : OpSpec :=
  fun _ inBufs outIdx c =>
    if outIdx != 0 then none
    else match inBufs with
      | [src] => (src.data c).map f
      | _ => none

def binarySpec (f : Int → Int → Int) : OpSpec :=
  fun _ inBufs outIdx c =>
    if outIdx != 0 then none
    else match inBufs with
      | [a, b] =>
        let cb := c.take b.rank
        match a.data c, b.data cb with
        | some va, some vb => some (f va vb)
        | _, _ => none
      | _ => none

def stencil3_1DSpec : OpSpec :=
  fun _ inBufs outIdx c =>
    if outIdx != 0 then none
    else match inBufs with
      | [src] =>
        let x := c.getD 0 0
        match src.data [x - 1], src.data [x], src.data [x + 1] with
        | some a, some b, some d => some (a + 2 * b + d)
        | _, _, _ => none
      | _ => none

def sum3x3Spec : OpSpec :=
  fun _ inBufs outIdx c =>
    if outIdx != 0 then none
    else match inBufs with
      | [src] =>
        let x := c.getD 0 0
        let y := c.getD 1 0
        let offsets : List (Int × Int) :=
          [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        offsets.foldlM (fun acc (dx, dy) => (src.data [x + dx, y + dy]).map (acc + ·)) 0
      | _ => none

def addScalarSpec : OpSpec :=
  fun scalars inBufs outIdx c =>
    if outIdx != 0 then none
    else match scalars, inBufs with
      | [k], [src] => (src.data c).map (· + k)
      | _, _ => none

def scaleBiasSpec : OpSpec :=
  fun scalars inBufs outIdx c =>
    if outIdx != 0 then none
    else match scalars, inBufs with
      | [s], [x, b] =>
        match x.data c, b.data [c.getD 0 0] with
        | some vx, some vb => some (vx * s + vb)
        | _, _ => none
      | _, _ => none

def split2Spec : OpSpec :=
  fun _ inBufs outIdx c =>
    match inBufs with
    | [src] =>
      match outIdx with
      | 0 => (src.data c).map (· + 1)
      | 1 => (src.data c).map (· * 3)
      | _ => none
    | _ => none

def upsample2_1DSpec : OpSpec :=
  fun _ inBufs outIdx c =>
    if outIdx != 0 then none
    else match inBufs with
      | [src] => src.data [slinkyDiv (c.getD 0 0) 2]
      | _ => none

def downsample2_1DSpec : OpSpec :=
  fun _ inBufs outIdx c =>
    if outIdx != 0 then none
    else match inBufs with
      | [src] =>
        let x := c.getD 0 0
        match src.data [2 * x], src.data [2 * x + 1] with
        | some a, some b => some (a + b)
        | _, _ => none
      | _ => none

def catalogOpEnv : OpEnv :=
  { ops := fun id =>
      if id == opAdd1 then some (unarySpec (· + 1))
      else if id == opMul2 then some (unarySpec (· * 2))
      else if id == opNeg then some (unarySpec (- ·))
      else if id == opBinAdd then some (binarySpec (· + ·))
      else if id == opBinMul then some (binarySpec (· * ·))
      else if id == opStencil3_1D then some stencil3_1DSpec
      else if id == opSum3x3 then some sum3x3Spec
      else if id == opAddScalar then some addScalarSpec
      else if id == opScaleBias then some scaleBiasSpec
      else if id == opSplit2 then some split2Spec
      else if id == opUpsample2_1D then some upsample2_1DSpec
      else if id == opDownsample2_1D then some downsample2_1DSpec
      else none }

/-! ### 3. Imperative `RuntimeCallback` Implementations -/

def unaryCb (f : Int → Int) : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf src c with
          | some v =>
            match curH.writeBuf dst c (f v) with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _ => .error 1

def binaryCb (f : Int → Int → Int) : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [a, b], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let cb := c.take b.rank
          match h.readBuf a c, h.readBuf b cb with
          | some va, some vb =>
            match curH.writeBuf dst c (f va vb) with
            | some h' => .ok h'
            | none => .error 1
          | _, _ => .error 1) h
    | _, _ => .error 1

def stencil3_1DCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let x := c.getD 0 0
          match h.readBuf src [x - 1], h.readBuf src [x], h.readBuf src [x + 1] with
          | some a, some b, some d =>
            match curH.writeBuf dst c (a + 2 * b + d) with
            | some h' => .ok h'
            | none => .error 1
          | _, _, _ => .error 1) h
    | _, _ => .error 1

def sum3x3Cb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        let offsets : List (Int × Int) :=
          [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let x := c.getD 0 0
          let y := c.getD 1 0
          match offsets.foldlM (fun (acc : Int) (dx, dy) => (h.readBuf src [x + dx, y + dy]).map (acc + ·)) (0 : Int) with
          | some total =>
            match curH.writeBuf dst c total with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _ => .error 1

def addScalarCb : RuntimeCallback :=
  fun inBufs outBufs scalars h =>
    match inBufs, outBufs, scalars with
    | [src], [dst], [k] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf src c with
          | some v =>
            match curH.writeBuf dst c (v + k) with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _, _ => .error 1

def scaleBiasCb : RuntimeCallback :=
  fun inBufs outBufs scalars h =>
    match inBufs, outBufs, scalars with
    | [x, b], [dst], [s] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf x c, h.readBuf b [c.getD 0 0] with
          | some vx, some vb =>
            match curH.writeBuf dst c (vx * s + vb) with
            | some h' => .ok h'
            | none => .error 1
          | _, _ => .error 1) h
    | _, _, _ => .error 1

def split2Cb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst0, dst1] =>
      let writeOne (dst : BufferVal) (f : Int → Int) (cur : Heap) : Except Int Heap :=
        if dst.isEmpty || dst.isNull then .ok cur
        else
          (Box.allCoords dst.domain).foldlM (fun curH c =>
            match h.readBuf src c with
            | some v =>
              match curH.writeBuf dst c (f v) with
              | some h' => .ok h'
              | none => .error 1
            | none => .error 1) cur
      match writeOne dst0 (· + 1) h with
      | .ok h1 => writeOne dst1 (· * 3) h1
      | .error e => .error e
    | _, _ => .error 1

def upsample2_1DCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf src [slinkyDiv (c.getD 0 0) 2] with
          | some v =>
            match curH.writeBuf dst c v with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _ => .error 1

def downsample2_1DCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let x := c.getD 0 0
          match h.readBuf src [2 * x], h.readBuf src [2 * x + 1] with
          | some a, some b =>
            match curH.writeBuf dst c (a + b) with
            | some h' => .ok h'
            | none => .error 1
          | _, _ => .error 1) h
    | _, _ => .error 1

/-- Lowered `slinky::copy` callback matching C++ `implement_copies` (`outputs = [src, dst]` or
    `[src, dst, pad]`) as well as `[src] → [dst]`. -/
def copyCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    let resolved : Option (BufferVal × BufferVal × Option BufferVal) :=
      match inBufs, outBufs with
      | [], [src, dst] => some (src, dst, none)
      | [], [src, dst, pad] => some (src, dst, some pad)
      | [src], [dst] => some (src, dst, none)
      | [src, pad], [dst] => some (src, dst, some pad)
      | _, _ => none
    match resolved with
    | none => .error 1
    | some (src, dst, pad?) =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let cSrc := c.take src.rank
          if !src.isNull && src.containsCoord cSrc then
            match h.readBuf src cSrc with
            | some v =>
              match curH.writeBuf dst c v with
              | some h' => .ok h'
              | none => .error 1
            | none => .error 1
          else
            match pad? with
            | some pad =>
              let cPad := c.take pad.rank
              if !pad.isNull && pad.containsCoord cPad then
                match h.readBuf pad cPad with
                | some v =>
                  match curH.writeBuf dst c v with
                  | some h' => .ok h'
                  | none => .error 1
                | none => .error 1
              else .error 1
            | none => .ok curH) h

def catalogRtEnv : RuntimeOpEnv :=
  { ops := fun id =>
      if id == opAdd1 then some (unaryCb (· + 1))
      else if id == opMul2 then some (unaryCb (· * 2))
      else if id == opNeg then some (unaryCb (- ·))
      else if id == opBinAdd then some (binaryCb (· + ·))
      else if id == opBinMul then some (binaryCb (· * ·))
      else if id == opStencil3_1D then some stencil3_1DCb
      else if id == opSum3x3 then some sum3x3Cb
      else if id == opAddScalar then some addScalarCb
      else if id == opScaleBias then some scaleBiasCb
      else if id == opSplit2 then some split2Cb
      else if id == opUpsample2_1D then some upsample2_1DCb
      else if id == opDownsample2_1D then some downsample2_1DCb
      else if id == opCopy then some copyCb
      else none }

/-! ### 4. Translating C++ `"init_semaphores"` Calls for Lean Execution -/

/-- Expand C++ `slide_and_fold_storage.cc`'s `"init_semaphores"` `call_stmt` into Lean's
    explicit `semaphoreInit` loops over the 2D ring-folded semaphore buffer:
    first zero all physical folded slots, then set `k = bufMin sem 1` to `1`. -/
def expandInitSemaphores (freshBase : Nat) (s : Stmt) : Stmt :=
  let vS : Var := ⟨freshBase⟩
  let vK : Var := ⟨freshBase + 1⟩
  let rec go : Stmt → Stmt
    | .callStmt id ins outs scalars attrs =>
      match ins, outs, scalars with
      | [], [sem], [] =>
        if id == opInitSemaphores then
          let lo0 := Expr.bufMin sem 0
          let hi0 := Expr.bufMax sem 0
          let lo1 := Expr.bufMin sem 1
          let hi1 := Expr.bufMax sem 1
          let ff1 := Expr.bufFoldFactor sem 1
          let zeroHi1 := Expr.select (.lt (.const 0) ff1)
            (.min hi1 (.sub (.add lo1 ff1) (.const 1))) hi1
          let zeroLoop :=
            Stmt.loop vS (.const 1) { min := some lo0, max := some hi0 } (some (.const 1))
              (Stmt.loop vK (.const 1) { min := some lo1, max := some zeroHi1 } (some (.const 1))
                (.check (Expr.semaphoreInit (Expr.bufferAt sem [some (.var vS), some (.var vK)]) (some (.const 0)))))
          let oneLoop :=
            Stmt.loop vS (.const 1) { min := some lo0, max := some hi0 } (some (.const 1))
              (.check (Expr.semaphoreInit (Expr.bufferAt sem [some (.var vS), some lo1]) (some (.const 1))))
          .block [zeroLoop, oneLoop]
        else .callStmt id ins outs scalars attrs
      | _, _, _ => .callStmt id ins outs scalars attrs
    | .letStmt lets body isCl isCo maxS => .letStmt lets (go body) isCl isCo maxS
    | .block ss => .block (ss.map go)
    | .loop sym mw b stp body => .loop sym mw b stp (go body)
    | .allocate sym storage es dims body => .allocate sym storage es dims (go body)
    | .makeBuffer sym base? es? dims body => .makeBuffer sym base? es? dims (go body)
    | .cloneBuffer sym src body => .cloneBuffer sym src (go body)
    | .cropBuffer sym src b body => .cropBuffer sym src b (go body)
    | .cropDim sym src d b body => .cropDim sym src d b (go body)
    | .sliceBuffer sym src atC body => .sliceBuffer sym src atC (go body)
    | .sliceDim sym src d atC body => .sliceDim sym src d atC (go body)
    | .transpose sym src ds body => .transpose sym src ds (go body)
    | .async sym? t b => .async sym? (go t) (go b)
    | other => other
  go s

end Slinky.Interop
