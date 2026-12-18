/-
Worked Example 1: 1D Elementwise Pipeline (`mul2 → add1`, from Slinky `README.md`).

Demonstrates:
1. Input IR (`PipelineSpec`) with a tiled `LoopNest` schedule.
2. Output IR (`Pipeline`) with `allocate`, `loop`, `cropDim`, and `callStmt`.
3. Executable test (`runElementwiseTest`, run via `lake test`) comparing
   `evalFuncGraphOrdered` and `execPipeline`.
4. A mechanized Lean proof (`elementwise_tiled_refines`) proving that for arbitrary
   bounds `[lo, hi]`, arbitrary tile size `step > 0`, and arbitrary elementwise ops
   refining `OpSpec`, the tiled Output IR pipeline satisfies `OutputsMatchFunctional`.
-/

module

public import Slinky.Correctness

@[expose] public section

namespace Slinky.Examples.Elementwise

-- Symbolic variables and IDs
def vIn  : Var := ⟨0⟩
def vTmp : Var := ⟨1⟩
def vOut : Var := ⟨2⟩
def vI   : Var := ⟨3⟩
def vJ   : Var := ⟨4⟩
def vK   : Var := ⟨5⟩

def opMul2 : OpId := ⟨0⟩
def opAdd1 : OpId := ⟨1⟩

/-- Input IR for the 1D `mul2 → add1` pipeline with a `LoopNest` tiling `(out, j)` by `step`. -/
def elementwiseSpec (step : Int) : PipelineSpec :=
  let bIn  := BufferExpr.make vIn  1 (.const 4)
  let bTmp := BufferExpr.make vTmp 1 (.const 4)
  let bOut := BufferExpr.make vOut 1 (.const 4)
  let fMul : Func :=
    { id := ⟨0⟩
      kind := .call opMul2 [] { name := "mul2" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vI)] }]
      outputs := [{ buffer := vTmp, dims := [vI] }] }
  let fAdd : Func :=
    { id := ⟨1⟩
      kind := .call opAdd1 [] { name := "add1" }
      inputs := [{ buffer := vTmp, bounds := [IntervalExpr.point (.var vJ)] }]
      outputs := [{ buffer := vOut, dims := [vJ] }] }
  let (_, nest) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vJ⟩] (.const step)
  { args := []
    inputs := [vIn]
    outputs := [vOut]
    buffers := [bIn, bTmp, bOut]
    funcs := [fMul, fAdd]
    loops := nest }

/-- Manually lowered tiled Output IR `Pipeline` for `elementwiseSpec step`. -/
def elementwiseTiledPipeline (step : Int) : Pipeline :=
  let tile : IntervalExpr :=
    IntervalExpr.bounds (.var vK) (.sub (.add (.var vK) (.const step)) (.const 1))
  let tmpDim : DimExpr :=
    { bounds := IntervalExpr.bufBounds vOut 0
      stride := none
      foldFactor := none }
  let loopBody : Stmt :=
    .block [
      .cropDim vTmp vTmp 0 tile (.callStmt opMul2 [vIn] [vTmp]),
      .cropDim vOut vOut 0 tile (.callStmt opAdd1 [vTmp] [vOut])
    ]
  let body : Stmt :=
    .allocate vTmp .automatic (.const 4) [tmpDim]
      (.loop vK Stmt.loopSerial (IntervalExpr.bufBounds vOut 0) (some (.const step)) loopBody)
  { args := [], inputs := [vIn], outputs := [vOut], body := body }

/-- Build a generic 1D unary elementwise `OpSpec` from `fn : Val → Val`. -/
def unaryOpSpec (fn : Val → Val) : OpSpec :=
  fun _ inBufs _ c =>
    match inBufs with
    | [src] => (src.data [c.getD 0 0]).map fn
    | _ => none

/-- Build a generic 1D unary elementwise `RuntimeCallback` from `fn : Val → Val`. -/
def unaryRuntimeCb (fn : Val → Val) : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        let coords := Box.allCoords dst.domain
        coords.foldlM (fun curH c =>
          match h.readBuf src [c.getD 0 0] with
          | some v =>
            match curH.writeBuf dst c (fn v) with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _ => .error 1

-- Concrete executable `#guard` test: `[0..9]` with tile size `3` (includes partial tail tile `[9, 9]`).
def testOpEnv : OpEnv :=
  { ops := fun id =>
      if id == opMul2 then some (unaryOpSpec (· * 2))
      else if id == opAdd1 then some (unaryOpSpec (· + 1))
      else none }

def testRtEnv : RuntimeOpEnv :=
  { ops := fun id =>
      if id == opMul2 then some (unaryRuntimeCb (· * 2))
      else if id == opAdd1 then some (unaryRuntimeCb (· + 1))
      else none }

/-- Smoke-test runner for the 1D tiled elementwise pipeline (`[0..9]`, tile size `3`). -/
def runElementwiseTest : Bool :=
  let dim10 : DimVal := ⟨0, 9, 4, DimVal.unfolded⟩
  let (_, inBuf, h1) := Heap.empty.allocInit [dim10] 4 (fun c => some (c.getD 0 0 + 10))
  let (_, outBuf, h2) := h1.alloc [dim10] 4
  let spec := elementwiseSpec 3
  let pipe := elementwiseTiledPipeline 3
  match evalFuncGraphOrdered testOpEnv spec [] [inBuf] [readMathBuf h2 inBuf] [outBuf],
        execPipeline testRtEnv 100 pipe [] [inBuf] [outBuf] (RuntimeState.ofHeap h2) with
  | .ok [expectedOut], .ok (.ok stFinal) =>
    (Interval.elements ⟨0, 9⟩).all fun x =>
      stFinal.heap.readBuf outBuf [x] == expectedOut.data [x] &&
      stFinal.heap.readBuf outBuf [x] == some ((x + 10) * 2 + 1)
  | _, _ => false

/-! ### Mechanized End-to-End Refinement Proof

We prove that for ANY bounds `[lo, hi]`, ANY positive tile size `step > 0`, ANY pure functions
`f g : Val → Val`, and ANY runtime callbacks `cbMul, cbAdd` satisfying `CallbackMatchesSpec`,
executing `elementwiseTiledPipeline step` yields final output buffer values matching the
functional semantics `EvalFuncGraph` of `elementwiseSpec step`.
-/

/-- Helper: 1D unfolded identity-mapped buffer descriptor. -/
def isSimple1DBuf (b : BufferVal) (id : AllocId) (lo hi : Int) : Prop :=
  b.backing = .alloc id ∧
  b.elemSize = 4 ∧
  b.dims = [⟨lo, hi, 4, DimVal.unfolded⟩] ∧
  b.coordMap = CoordMap.identity 1

private theorem simple1D_containsCoord_iff {b : BufferVal} {id : AllocId} {lo hi : Int}
    (hb : isSimple1DBuf b id lo hi) (x : Int) :
    b.ContainsCoord [x] ↔ lo ≤ x ∧ x ≤ hi := by
  rcases hb with ⟨_, _, hdims, _⟩
  constructor
  · intro h
    have h0 := h 0 ⟨lo, hi, 4, DimVal.unfolded⟩ (by simp [hdims])
    rcases h0 with hst | hbounds
    · simp at hst
    · simpa using hbounds
  · rintro ⟨h1, h2⟩ i d hd
    rw [hdims] at hd
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hd
      subst hd
      right; simpa using And.intro h1 h2
    | succ i' =>
      simp at hd

private theorem simple1D_readBuf_eq {h : Heap} {b : BufferVal} {id : AllocId}
    {lo hi x : Int} {a : Alloc}
    (hb : isSimple1DBuf b id lo hi) (ha : h.get? id = some a)
    (halive : a.alive = true) (hadims : a.dims = [⟨lo, hi, 4, DimVal.unfolded⟩])
    (hx : lo ≤ x ∧ x ≤ hi) :
    h.readBuf b [x] = a.cells [x] := by
  rcases hb with ⟨hback, _, hdims, hmap⟩
  unfold Heap.readBuf
  have hcont : b.containsCoord [x] = true := by
    simp [BufferVal.containsCoord, hdims, DimVal.contains, hx.1, hx.2]
  simp [hcont, hback, ha, halive, Alloc.read, BufferVal.toAllocCoord, hmap, CoordMap.identity,
    CoordMap.eval, foldCoord, hadims, DimVal.slotCoord, DimVal.unfolded]

private theorem crop_1d_readBuf_eq {h : Heap} {b : BufferVal} {id : AllocId}
    {lo hi aLo aHi x : Int} {a : Alloc}
    (hb : isSimple1DBuf b id lo hi) (ha : h.get? id = some a)
    (halive : a.alive = true) (hadims : a.dims = [⟨lo, hi, 4, DimVal.unfolded⟩])
    (hxIn : lo ≤ x ∧ x ≤ hi) (hxCrop : aLo ≤ x ∧ x ≤ aHi) :
    h.readBuf (b.cropDim 0 aLo aHi) [x] = a.cells [x] := by
  rcases hb with ⟨hback, _, hdims, hmap⟩
  have hnotlt : ¬ (min aHi hi < max aLo lo) := by omega
  have hcrop : b.cropDim 0 aLo aHi =
      BufferVal.mk b.backing b.elemSize
        [⟨max aLo lo, min aHi hi, 4, DimVal.unfolded⟩] b.coordMap := by
    unfold BufferVal.cropDim
    simp [hdims, hnotlt]
  rw [hcrop]
  unfold Heap.readBuf
  have hcont : (BufferVal.mk b.backing b.elemSize
      [⟨max aLo lo, min aHi hi, 4, DimVal.unfolded⟩] b.coordMap).containsCoord [x] = true := by
    simp only [BufferVal.containsCoord, List.zipIdx_cons, List.zipIdx_nil, List.all_cons,
      List.all_nil, Bool.and_true, List.getD_eq_getElem?_getD, List.getElem?_cons_zero,
      Option.getD_some, DimVal.contains, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
    right
    have h1 := hxIn.1; have h2 := hxIn.2; have h3 := hxCrop.1; have h4 := hxCrop.2
    omega
  rw [hcont]
  simp [hback, ha, halive, Alloc.read, BufferVal.toAllocCoord, hmap, CoordMap.identity,
    CoordMap.eval, foldCoord, hadims, DimVal.slotCoord, DimVal.unfolded]

/-- Loop invariant for `elementwiseTiledPipeline`:
    - `inBuf` and `outBuf` and `tmpBuf` remain live with unchanged metadata
    - `inBuf` cells are completely preserved
    - For every coordinate `x ∈ [lo, hi]` covered by any already-completed tile `i ∈ done`,
      `outBuf` holds `(inVal x).map (g ∘ f)` (computed from initial `inBuf`!). -/
private structure ElemLoopInv (f g : Val → Val)
    (inId tmpId outId : AllocId) (lo hi step : Int)
    (aIn₀ : Alloc) (done : List Int) (h : Heap) : Prop where
  in_preserved : h.get? inId = some aIn₀
  tmp_live     : ∃ aTmp, h.get? tmpId = some aTmp ∧ aTmp.alive = true ∧
                  aTmp.dims = [⟨lo, hi, 1, DimVal.unfolded⟩] ∧ aTmp.elemSize = 4
  out_live     : ∃ aOut, h.get? outId = some aOut ∧ aOut.alive = true ∧
                  aOut.dims = [⟨lo, hi, 4, DimVal.unfolded⟩] ∧ aOut.elemSize = 4 ∧
                  ∀ x : Int, lo ≤ x → x ≤ hi →
                    (∃ i ∈ done, i ≤ x ∧ x ≤ i + step - 1) →
                    aOut.cells [x] = (aIn₀.cells [x]).map (fun v => g (f v))

/-- Single tile step: executing one iteration `i` of `loopBody` preserves `ElemLoopInv`
    and extends `done` with `i`. -/
private theorem elem_loop_body_step
    {f g : Val → Val} {rtEnv : RuntimeOpEnv} {cbMul cbAdd : RuntimeCallback}
    (hMul : rtEnv.ops opMul2 = some cbMul)
    (hAdd : rtEnv.ops opAdd1 = some cbAdd)
    (hMulSpec : CallbackMatchesSpec cbMul (unaryOpSpec f))
    (hAddSpec : CallbackMatchesSpec cbAdd (unaryOpSpec g))
    {inBuf tmpBuf outBuf : BufferVal} {inId tmpId outId : AllocId}
    {lo hi step : Int} {aIn₀ : Alloc}
    (hIn : isSimple1DBuf inBuf inId lo hi)
    (hOut : isSimple1DBuf outBuf outId lo hi)
    (hTmpBack : tmpBuf.backing = .alloc tmpId)
    (hTmpDims : tmpBuf.dims = [⟨lo, hi, 1, DimVal.unfolded⟩])
    (hTmpMap : tmpBuf.coordMap = CoordMap.identity 1)
    (_hTmpElem : tmpBuf.elemSize = 4)
    (hInAlive : aIn₀.alive = true)
    (hInDims : aIn₀.dims = [⟨lo, hi, 4, DimVal.unfolded⟩])
    (hDisjInTmp : inId ≠ tmpId) (hDisjInOut : inId ≠ outId) (hDisjTmpOut : tmpId ≠ outId)
    {done : List Int} {i : Int} {st st' : RuntimeState}
    (hInv : ElemLoopInv f g inId tmpId outId lo hi step aIn₀ done st.heap)
    (hEval : EvalStmt rtEnv
      (((Env.empty.set vIn (.buf inBuf)).set vOut (.buf outBuf)).set vTmp (.buf tmpBuf)
        |>.set vK (.int i))
      st
      (.block [
        .cropDim vTmp vTmp 0 (IntervalExpr.bounds (.var vK) (.sub (.add (.var vK) (.const step)) (.const 1)))
          (.callStmt opMul2 [vIn] [vTmp]),
        .cropDim vOut vOut 0 (IntervalExpr.bounds (.var vK) (.sub (.add (.var vK) (.const step)) (.const 1)))
          (.callStmt opAdd1 [vTmp] [vOut])
      ])
      (.ok st')) :
    ElemLoopInv f g inId tmpId outId lo hi step aIn₀ (i :: done) st'.heap := by
  -- Decompose the block into its two cropDim/callStmt steps.
  cases hEval with
  | block hStmts =>
    cases hStmts with
    | cons_ok hStep1 hRest1 =>
      cases hRest1 with
      | cons_ok hStep2 hRest2 =>
        cases hRest2 with
        | nil =>
          -- Step 1: cropDim tmp + call mul2
          cases hStep1 with
          | cropDim hLkTmp1 hIv1 hCall1 =>
            cases hCall1 with
            | call_ok hInLk1 hOutLk1 hSc1 hOp1 hCb1 =>
              -- Step 2: cropDim out + call add1
              cases hStep2 with
              | cropDim hLkOut2 hIv2 hCall2 =>
                cases hCall2 with
                | call_ok hInLk2 hOutLk2 hSc2 hOp2 hCb2 =>
                  -- Simplify environment lookups and interval evaluations.
                  have hEnvTmp : (((Env.empty.set vIn (.buf inBuf)).set vOut (.buf outBuf)).set vTmp (.buf tmpBuf)
                      |>.set vK (.int i)).lookupBuf vTmp = some tmpBuf := by
                    simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?, vTmp, vK]
                  have hEnvOut : (((Env.empty.set vIn (.buf inBuf)).set vOut (.buf outBuf)).set vTmp (.buf tmpBuf)
                      |>.set vK (.int i)).lookupBuf vOut = some outBuf := by
                    simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?, vTmp, vOut, vK]
                  rw [hEnvTmp] at hLkTmp1; injection hLkTmp1 with hTmpEq; subst hTmpEq
                  rw [hEnvOut] at hLkOut2; injection hLkOut2 with hOutEq; subst hOutEq
                  -- Evaluate the tile interval `[i, i + step - 1]` for both steps.
                  simp only [IntervalExpr.bounds, Expr.add, Expr.sub,
                    evalIntervalExprWithDefault, evalOptIntExpr, evalIntExpr, evalExpr,
                    evalBinOp, evalIntBinOp, Env.set, vIn, vTmp, vOut, vK, beq_self_eq_true,
                    ↓reduceIte, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hIv1 hIv2
                  rcases hIv1 with ⟨rfl, rfl⟩
                  rcases hIv2 with ⟨rfl, rfl⟩
                  -- Resolve lookupBuffers and scalars for call 1 and call 2.
                  simp [lookupBuffers, Env.lookupBuf, RuntimeVal.asBuf?, Env.set,
                    vIn, vTmp, vOut, vK] at hInLk1 hOutLk1 hInLk2 hOutLk2
                  subst hInLk1 hOutLk1 hInLk2 hOutLk2
                  simp only [evalIntExprList, Except.ok.injEq, Prod.mk.injEq] at hSc1 hSc2
                  rcases hSc1 with ⟨rfl, rfl⟩
                  rcases hSc2 with ⟨rfl, rfl⟩
                  rw [hMul] at hOp1; injection hOp1 with hCbMulEq; subst hCbMulEq
                  rw [hAdd] at hOp2; injection hOp2 with hCbAddEq; subst hCbAddEq
                  rename_i hMid hFinal
                  -- Apply CallbackMatchesSpec to both callbacks.
                  obtain ⟨hMulWrite, hMulOutPres, hMulFrame⟩ := hMulSpec _ _ _ _ _ hCb1
                  obtain ⟨hAddWrite, hAddOutPres, hAddFrame⟩ := hAddSpec _ _ _ _ _ hCb2
                  -- Extract pre-state allocations from invariant.
                  obtain ⟨aTmp₀, hATmp₀, hATmp₀Alive, hATmp₀Dims, hATmp₀Elem⟩ := hInv.tmp_live
                  obtain ⟨aOut₀, hAOut₀, hAOut₀Alive, hAOut₀Dims, hAOut₀Elem, hAOut₀Done⟩ := hInv.out_live
                  -- Helper facts about cropped tmp and cropped out backing IDs.
                  let cropTmp := tmpBuf.cropDim 0 i (i + step - 1)
                  let cropOut := outBuf.cropDim 0 i (i + step - 1)
                  have hCropTmpBack : ∀ id, cropTmp.backing = .alloc id → id = tmpId := by
                    intro id hid
                    dsimp [cropTmp] at hid
                    unfold BufferVal.cropDim at hid
                    rw [hTmpDims] at hid
                    simp only [List.length_cons, List.length_nil, Nat.zero_lt_succ, ↓reduceDIte,
                      List.getElem_cons_zero] at hid
                    split at hid
                    · simp at hid
                    · rw [hTmpBack] at hid; injection hid with heq; exact heq.symm
                  have hCropOutBack : ∀ id, cropOut.backing = .alloc id → id = outId := by
                    intro id hid
                    dsimp [cropOut] at hid
                    unfold BufferVal.cropDim at hid
                    rw [hOut.2.2.1] at hid
                    simp only [List.length_cons, List.length_nil, Nat.zero_lt_succ, ↓reduceDIte,
                      List.getElem_cons_zero] at hid
                    split at hid
                    · simp at hid
                    · rw [hOut.1] at hid; injection hid with heq; exact heq.symm
                  have hInNotInTmp : inId ∉ [cropTmp].filterMap BufferVal.allocId? := by
                    simp only [List.filterMap_cons, List.filterMap_nil, BufferVal.allocId?,
                      BufBacking.allocId?]
                    cases hb : cropTmp.backing with
                    | none => simp
                    | const _ => simp
                    | alloc id =>
                      have := hCropTmpBack id hb
                      subst this
                      simp [hDisjInTmp]
                  have hOutNotInTmp : outId ∉ [cropTmp].filterMap BufferVal.allocId? := by
                    simp only [List.filterMap_cons, List.filterMap_nil, BufferVal.allocId?,
                      BufBacking.allocId?]
                    cases hb : cropTmp.backing with
                    | none => simp
                    | const _ => simp
                    | alloc id =>
                      have := hCropTmpBack id hb
                      subst this
                      simp [Ne.symm hDisjTmpOut]
                  have hInNotInOut : inId ∉ [cropOut].filterMap BufferVal.allocId? := by
                    simp only [List.filterMap_cons, List.filterMap_nil, BufferVal.allocId?,
                      BufBacking.allocId?]
                    cases hb : cropOut.backing with
                    | none => simp
                    | const _ => simp
                    | alloc id =>
                      have := hCropOutBack id hb
                      subst this
                      simp [hDisjInOut]
                  have hTmpNotInOut : tmpId ∉ [cropOut].filterMap BufferVal.allocId? := by
                    simp only [List.filterMap_cons, List.filterMap_nil, BufferVal.allocId?,
                      BufBacking.allocId?]
                    cases hb : cropOut.backing with
                    | none => simp
                    | const _ => simp
                    | alloc id =>
                      have := hCropOutBack id hb
                      subst this
                      simp [hDisjTmpOut]
                  -- Step 1 preserves `inId` and `outId`.
                  have hIn1 : _ = some aIn₀ := hMulFrame inId aIn₀ hInNotInTmp hInv.in_preserved
                  have hOut1 : _ = some aOut₀ := hMulFrame outId aOut₀ hOutNotInTmp hAOut₀
                  -- Step 2 preserves `inId`.
                  have hIn2 : _ = some aIn₀ := hAddFrame inId aIn₀ hInNotInOut hIn1
                  -- Determine `tmpId` after step 1 and step 2.
                  have hTmp1 : ∃ aTmp₁ : Alloc, hMid.get? tmpId = some aTmp₁ ∧ aTmp₁.alive = true ∧
                      aTmp₁.dims = [⟨lo, hi, 1, DimVal.unfolded⟩] ∧ aTmp₁.elemSize = 4 := by
                    cases hb : cropTmp.backing with
                    | none =>
                      have hnot : tmpId ∉ [cropTmp].filterMap BufferVal.allocId? := by
                        simp [BufferVal.allocId?, BufBacking.allocId?, hb]
                      exact ⟨aTmp₀, hMulFrame tmpId aTmp₀ hnot hATmp₀,
                        hATmp₀Alive, hATmp₀Dims, hATmp₀Elem⟩
                    | const _ =>
                      have hnot : tmpId ∉ [cropTmp].filterMap BufferVal.allocId? := by
                        simp [BufferVal.allocId?, BufBacking.allocId?, hb]
                      exact ⟨aTmp₀, hMulFrame tmpId aTmp₀ hnot hATmp₀,
                        hATmp₀Alive, hATmp₀Dims, hATmp₀Elem⟩
                    | alloc id =>
                      have hid := hCropTmpBack id hb
                      subst id
                      obtain ⟨aTmp₁, hget, hd, he, _, hal, _⟩ :=
                        hMulOutPres cropTmp tmpId aTmp₀ (by simp [cropTmp]) hb hATmp₀
                      exact ⟨aTmp₁, hget, hal.trans hATmp₀Alive, hd.trans hATmp₀Dims, he.trans hATmp₀Elem⟩
                  obtain ⟨aTmp₁, hATmp₁, hATmp₁Alive, hATmp₁Dims, hATmp₁Elem⟩ := hTmp1
                  have hTmp2 : _ = some aTmp₁ := hAddFrame tmpId aTmp₁ hTmpNotInOut hATmp₁
                  -- Now case-split on whether the tile `[i, i + step - 1]` overlaps `[lo, hi]`!
                  by_cases hOverlap : max i lo ≤ min (i + step - 1) hi
                  · -- Non-empty tile! Both `cropTmp` and `cropOut` are non-null and non-empty.
                    have hNotEmpty : ¬ (min (i + step - 1) hi < max i lo) := by omega
                    have hCropTmpBackEq : cropTmp.backing = .alloc tmpId := by
                      dsimp [cropTmp, BufferVal.cropDim]
                      simp [hTmpDims, hNotEmpty, hTmpBack]
                    have hCropOutBackEq : cropOut.backing = .alloc outId := by
                      dsimp [cropOut, BufferVal.cropDim]
                      simp [hOut.2.2.1, hNotEmpty, hOut.1]
                    have hCropTmpNull : cropTmp.isNull = false := by
                      simp [BufferVal.isNull, BufBacking.isNone, hCropTmpBackEq]
                    have hCropOutNull : cropOut.isNull = false := by
                      simp [BufferVal.isNull, BufBacking.isNone, hCropOutBackEq]
                    have hCropTmpEmpty : cropTmp.isEmpty = false := by
                      dsimp [cropTmp, BufferVal.isEmpty, BufferVal.cropDim]
                      simp [hTmpDims, DimVal.isEmpty, hNotEmpty]
                    have hCropOutEmpty : cropOut.isEmpty = false := by
                      dsimp [cropOut, BufferVal.isEmpty, BufferVal.cropDim]
                      simp [hOut.2.2.1, DimVal.isEmpty, hNotEmpty]
                    obtain ⟨aOut₂, hAOut₂, hAOut₂Dims, hAOut₂Elem, _, hAOut₂Alive, hAOut₂Pres⟩ :=
                      hAddOutPres cropOut outId aOut₀ (by simp [cropOut]) hCropOutBackEq hOut1
                    refine ⟨hIn2, ⟨aTmp₁, hTmp2, hATmp₁Alive, hATmp₁Dims, hATmp₁Elem⟩,
                      ⟨aOut₂, hAOut₂, hAOut₂Alive.trans hAOut₀Alive,
                        hAOut₂Dims.trans hAOut₀Dims, hAOut₂Elem.trans hAOut₀Elem, ?_⟩⟩
                    intro x hxLo hxHi hCov
                    by_cases hInTile : i ≤ x ∧ x ≤ i + step - 1
                    · -- `x` is inside the current tile `[i, i + step - 1]`!
                      have hContTmp : cropTmp.ContainsCoord [x] := by
                        intro idx d hd
                        dsimp [cropTmp, BufferVal.cropDim] at hd
                        simp only [hTmpDims, List.length_cons, List.length_nil, Nat.zero_lt_succ,
                          ↓reduceDIte, List.getElem_cons_zero, List.set_cons_zero] at hd
                        cases idx with
                        | zero =>
                          simp only [List.getElem?_cons_zero, Option.some.injEq] at hd
                          subst hd; right; simp; omega
                        | succ _ => simp at hd
                      have hContOut : cropOut.ContainsCoord [x] := by
                        intro idx d hd
                        dsimp [cropOut, BufferVal.cropDim] at hd
                        simp only [hOut.2.2.1, List.length_cons, List.length_nil, Nat.zero_lt_succ,
                          ↓reduceDIte, List.getElem_cons_zero, List.set_cons_zero] at hd
                        cases idx with
                        | zero =>
                          simp only [List.getElem?_cons_zero, Option.some.injEq] at hd
                          subst hd; right; simp; omega
                        | succ _ => simp at hd
                      -- Step 1 wrote `f (aIn₀.cells [x])` into `cropTmp` at `[x]`.
                      have hW1 := hMulWrite 0 cropTmp (by simp [cropTmp]) hCropTmpNull hCropTmpEmpty [x] hContTmp
                      -- Step 2 wrote `g (tmp[x])` into `cropOut` at `[x]`.
                      have hW2 := hAddWrite 0 cropOut (by simp [cropOut]) hCropOutNull hCropOutEmpty [x] hContOut
                      -- Relate `readBuf cropTmp [x]` to `readBuf tmpBuf [x]`.
                      have hReadTmpEq : hMid.readBuf cropTmp [x] = hMid.readBuf tmpBuf [x] := by
                        have hCropTmpVal : cropTmp =
                            BufferVal.mk tmpBuf.backing tmpBuf.elemSize
                              [⟨max i lo, min (i + step - 1) hi, 1, DimVal.unfolded⟩]
                              tmpBuf.coordMap := by
                          dsimp [cropTmp, BufferVal.cropDim]
                          simp [hTmpDims, hNotEmpty]
                        have h1 : hMid.readBuf cropTmp [x] = aTmp₁.cells [x] := by
                          rw [hCropTmpVal]
                          unfold Heap.readBuf
                          have hc : (BufferVal.mk tmpBuf.backing tmpBuf.elemSize
                              [⟨max i lo, min (i + step - 1) hi, 1, DimVal.unfolded⟩]
                              tmpBuf.coordMap).containsCoord [x] = true := by
                            simp only [BufferVal.containsCoord, List.zipIdx_cons, List.zipIdx_nil,
                              List.all_cons, List.all_nil, Bool.and_true, List.getD_eq_getElem?_getD,
                              List.getElem?_cons_zero, Option.getD_some, DimVal.contains,
                              Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
                            right; omega
                          rw [hc]
                          simp [hTmpBack, hATmp₁, hATmp₁Alive, Alloc.read, BufferVal.toAllocCoord,
                            hTmpMap, CoordMap.identity, CoordMap.eval, foldCoord, hATmp₁Dims,
                            DimVal.slotCoord, DimVal.unfolded]
                        have h2 : hMid.readBuf tmpBuf [x] = aTmp₁.cells [x] := by
                          unfold Heap.readBuf
                          have hc : tmpBuf.containsCoord [x] = true := by
                            simp [BufferVal.containsCoord, hTmpDims, DimVal.contains, hxLo, hxHi]
                          rw [hc]
                          simp [hTmpBack, hATmp₁, hATmp₁Alive, Alloc.read, BufferVal.toAllocCoord,
                            hTmpMap, CoordMap.identity, CoordMap.eval, foldCoord, hATmp₁Dims,
                            DimVal.slotCoord, DimVal.unfolded]
                        exact h1.trans h2.symm
                      have hReadOut2 : hFinal.readBuf cropOut [x] = aOut₂.cells [x] :=
                        crop_1d_readBuf_eq hOut hAOut₂ (hAOut₂Alive.trans hAOut₀Alive)
                          (hAOut₂Dims.trans hAOut₀Dims) ⟨hxLo, hxHi⟩ hInTile
                      have hReadIn0 : st.heap.readBuf inBuf [x] = aIn₀.cells [x] :=
                        simple1D_readBuf_eq hIn hInv.in_preserved hInAlive hInDims ⟨hxLo, hxHi⟩
                      rw [← hReadOut2, hW2]
                      simp only [List.map_cons, List.map_nil, unaryOpSpec, readMathBuf,
                        List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some]
                      rw [← hReadTmpEq, hW1]
                      simp only [List.map_cons, List.map_nil, unaryOpSpec, readMathBuf,
                        List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some,
                        hReadIn0, Option.map_map]
                      rfl
                    · -- `x` is outside the current tile `[i, i + step - 1]`, so it was covered by `done`!
                      have hInDone : ∃ i' ∈ done, i' ≤ x ∧ x ≤ i' + step - 1 := by
                        rcases hCov with ⟨i', hi', h1, h2⟩
                        rcases List.mem_cons.mp hi' with rfl | hmem
                        · exact absurd ⟨h1, h2⟩ hInTile
                        · exact ⟨i', hmem, h1, h2⟩
                      -- Show `[x]` is NOT in the written region of `[cropOut]`.
                      have hNotWritten : ¬ CellInWrittenRegion [cropOut] outId aOut₀.dims [x] := by
                        rintro ⟨ob, hob, _, _, c, hc, hfold⟩
                        simp only [List.mem_singleton] at hob
                        subst hob
                        have hc0 := hc 0 ⟨max i lo, min (i + step - 1) hi, 4, DimVal.unfolded⟩ (by
                          dsimp [cropOut, BufferVal.cropDim]
                          simp [hOut.2.2.1])
                        have hcBounds : max i lo ≤ c.getD 0 0 ∧ c.getD 0 0 ≤ min (i + step - 1) hi := by
                          rcases hc0 with hst | hbnd
                          · simp at hst
                          · exact hbnd
                        have hfoldEq : foldCoord aOut₀.dims (cropOut.toAllocCoord c) = [c.getD 0 0] := by
                          dsimp [cropOut, BufferVal.cropDim, BufferVal.toAllocCoord]
                          rw [hOut.2.2.1]
                          simp only [List.length_cons, List.length_nil, Nat.zero_lt_succ, ↓reduceDIte]
                          simp [hOut.2.2.2, CoordMap.identity, CoordMap.eval, foldCoord,
                            hAOut₀Dims, DimVal.slotCoord, DimVal.unfolded]
                        rw [hfoldEq] at hfold
                        injection hfold with hcx
                        omega
                      rw [hAOut₂Pres [x] hNotWritten]
                      exact hAOut₀Done x hxLo hxHi hInDone
                  · -- Empty tile (`max i lo > min (i + step - 1) hi`): `cropOut.backing = .none`,
                    -- so step 2 cannot touch `outId`, and no `x ∈ [lo, hi]` lies in `[i, i+step-1]`.
                    have hEmptyCond : min (i + step - 1) hi < max i lo := by omega
                    have hCropOutNone : cropOut.backing = .none := by
                      dsimp [cropOut, BufferVal.cropDim]
                      simp [hOut.2.2.1, hEmptyCond]
                    have hOutNotInOut : outId ∉ [cropOut].filterMap BufferVal.allocId? := by
                      simp [BufferVal.allocId?, BufBacking.allocId?, hCropOutNone]
                    have hOut2 : _ = some aOut₀ := hAddFrame outId aOut₀ hOutNotInOut hOut1
                    refine ⟨hIn2, ⟨aTmp₁, hTmp2, hATmp₁Alive, hATmp₁Dims, hATmp₁Elem⟩,
                      ⟨aOut₀, hOut2, hAOut₀Alive, hAOut₀Dims, hAOut₀Elem, ?_⟩⟩
                    intro x hxLo hxHi hCov
                    have hInDone : ∃ i' ∈ done, i' ≤ x ∧ x ≤ i' + step - 1 := by
                      rcases hCov with ⟨i', hi', h1, h2⟩
                      rcases List.mem_cons.mp hi' with rfl | hmem
                      · omega
                      · exact ⟨i', hmem, h1, h2⟩
                    exact hAOut₀Done x hxLo hxHi hInDone

/-- Induction over `EvalLoopIters` lifting `elem_loop_body_step` to any list of tile starts `iters`. -/
private theorem elem_loop_iters_sound
    {f g : Val → Val} {rtEnv : RuntimeOpEnv} {cbMul cbAdd : RuntimeCallback}
    (hMul : rtEnv.ops opMul2 = some cbMul)
    (hAdd : rtEnv.ops opAdd1 = some cbAdd)
    (hMulSpec : CallbackMatchesSpec cbMul (unaryOpSpec f))
    (hAddSpec : CallbackMatchesSpec cbAdd (unaryOpSpec g))
    {inBuf tmpBuf outBuf : BufferVal} {inId tmpId outId : AllocId}
    {lo hi step : Int} {aIn₀ : Alloc}
    (hIn : isSimple1DBuf inBuf inId lo hi)
    (hOut : isSimple1DBuf outBuf outId lo hi)
    (hTmpBack : tmpBuf.backing = .alloc tmpId)
    (hTmpDims : tmpBuf.dims = [⟨lo, hi, 1, DimVal.unfolded⟩])
    (hTmpMap : tmpBuf.coordMap = CoordMap.identity 1)
    (_hTmpElem : tmpBuf.elemSize = 4)
    (hInAlive : aIn₀.alive = true)
    (hInDims : aIn₀.dims = [⟨lo, hi, 4, DimVal.unfolded⟩])
    (hDisjInTmp : inId ≠ tmpId) (hDisjInOut : inId ≠ outId) (hDisjTmpOut : tmpId ≠ outId)
    (iters : List Int) :
    ∀ {done : List Int} {st st' : RuntimeState},
      ElemLoopInv f g inId tmpId outId lo hi step aIn₀ done st.heap →
      EvalLoopIters rtEnv
        (((Env.empty.set vIn (.buf inBuf)).set vOut (.buf outBuf)).set vTmp (.buf tmpBuf))
        st vK
        (.block [
          .cropDim vTmp vTmp 0 (IntervalExpr.bounds (.var vK) (.sub (.add (.var vK) (.const step)) (.const 1)))
            (.callStmt opMul2 [vIn] [vTmp]),
          .cropDim vOut vOut 0 (IntervalExpr.bounds (.var vK) (.sub (.add (.var vK) (.const step)) (.const 1)))
            (.callStmt opAdd1 [vTmp] [vOut])
        ])
        iters (.ok st') →
      ElemLoopInv f g inId tmpId outId lo hi step aIn₀ (iters.reverse ++ done) st'.heap := by
  induction iters with
  | nil =>
    intro done st st' hInv hLoop
    cases hLoop with
    | nil => simpa using hInv
  | cons i rest ih =>
    intro done st st' hInv hLoop
    cases hLoop with
    | cons_ok hBody hRest =>
      have hInv1 := elem_loop_body_step hMul hAdd hMulSpec hAddSpec
        hIn hOut hTmpBack hTmpDims hTmpMap _hTmpElem hInAlive hInDims
        hDisjInTmp hDisjInOut hDisjTmpOut hInv hBody
      have hInv2 := ih hInv1 hRest
      simpa [List.reverse_cons, List.append_assoc] using hInv2

/-- **Main Mechanized Refinement Theorem for the Tiled Elementwise Pipeline**:
    For ANY bounds `[lo, hi]`, ANY positive tile size `step > 0`, ANY pure elementwise
    functions `f g : Val → Val`, and ANY runtime callbacks matching `unaryOpSpec f` and
    `unaryOpSpec g`, every succeeding execution of `elementwiseTiledPipeline step` produces
    outputs matching the schedule-independent functional semantics `EvalFuncGraph` of
    `elementwiseSpec step`! -/
theorem elementwise_tiled_refines
    (f g : Val → Val) (lo hi step : Int) (hstep : 0 < step)
    (opEnv : OpEnv) (rtEnv : RuntimeOpEnv)
    (hOpMul : opEnv.ops opMul2 = some (unaryOpSpec f))
    (hOpAdd : opEnv.ops opAdd1 = some (unaryOpSpec g))
    {cbMul cbAdd : RuntimeCallback}
    (hRtMul : rtEnv.ops opMul2 = some cbMul)
    (hRtAdd : rtEnv.ops opAdd1 = some cbAdd)
    (hMulSpec : CallbackMatchesSpec cbMul (unaryOpSpec f))
    (hAddSpec : CallbackMatchesSpec cbAdd (unaryOpSpec g))
    (inBuf outBuf : BufferVal) (inId outId : AllocId) (aIn₀ aOut₀ : Alloc)
    (st₀ st₁ : RuntimeState)
    (hIn : isSimple1DBuf inBuf inId lo hi)
    (hOut : isSimple1DBuf outBuf outId lo hi)
    (hDisj : inId ≠ outId)
    (hGetIn : st₀.heap.get? inId = some aIn₀)
    (hInAlive : aIn₀.alive = true)
    (hInDims : aIn₀.dims = [⟨lo, hi, 4, DimVal.unfolded⟩])
    (hGetOut : st₀.heap.get? outId = some aOut₀)
    (hOutAlive : aOut₀.alive = true)
    (hOutDims : aOut₀.dims = [⟨lo, hi, 4, DimVal.unfolded⟩])
    (hOutElem : aOut₀.elemSize = 4)
    (hEval : EvalPipeline rtEnv (elementwiseTiledPipeline step) [] [inBuf] [outBuf] st₀ (.ok st₁)) :
    OutputsMatchFunctional opEnv (elementwiseSpec step) [] [inBuf] [outBuf] st₀.heap st₁.heap := by
  rcases hEval with ⟨_, _, _, hStmt⟩
  dsimp [elementwiseTiledPipeline, setupPipelineEnv] at hStmt
  generalize hOutRes : EvalOutcome.ok st₁ = outRes at hStmt
  cases hStmt with
  | allocate_fail _ _ _ =>
    simp at hOutRes
  | allocate_ok hElemE hDimsE _hElemGe _hDimsGe hAllocEq hLoopStmt =>
    -- Extract the allocated `tmp` buffer and heap.
    rename_i outLoop
    cases outLoop with
    | failed c stMid =>
      simp [EvalOutcome.freeOnExit] at hOutRes
    | ok stMid =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutRes
      simp [evalIntExpr, evalExpr] at hElemE
      rcases hElemE with ⟨rfl, rfl⟩
      simp [evalDimExprs, evalDimExpr, evalIntervalExpr, evalOptIntExpr, evalIntExpr,
        evalExpr, IntervalExpr.bufBounds, Expr.bufMin, Expr.bufMax,
        Env.lookupBuf, RuntimeVal.asBuf?, Env.set, vOut, evalBufField, BufferVal.dim,
        hOut.2.2.1] at hDimsE
      rcases hDimsE with ⟨rfl, rfl⟩
      have hDrop : dropTrailingBroadcasts [⟨lo, hi, 1, DimVal.unfolded⟩] =
          [⟨lo, hi, 1, DimVal.unfolded⟩] := by
        simp [dropTrailingBroadcasts, DimVal.isBroadcast]
      rw [hDrop] at hAllocEq
      -- Name the freshly allocated tmp id, buffer, and heap.
      set tmpId : AllocId := ⟨st₀.heap.allocs.length⟩
      set tmpBuf : BufferVal :=
        { backing := .alloc tmpId
          elemSize := 4
          dims := [⟨lo, hi, 1, DimVal.unfolded⟩]
          coordMap := CoordMap.identity 1 }
      have hAllocProd : st₀.heap.alloc [⟨lo, hi, 1, DimVal.unfolded⟩] 4 .automatic =
          (tmpId, tmpBuf, ⟨st₀.heap.allocs ++ [Alloc.empty [⟨lo, hi, 1, DimVal.unfolded⟩] 4 .automatic]⟩) := rfl
      rw [hAllocProd] at hAllocEq
      simp only [Prod.mk.injEq] at hAllocEq
      rcases hAllocEq with ⟨hIdEq, hBufEq, hHeapEq⟩
      subst hIdEq hBufEq hHeapEq
      dsimp only at hLoopStmt
      -- Fresh `tmpId` is distinct from pre-existing `inId` and `outId`.
      have hInLt : inId.id < st₀.heap.allocs.length := by
        unfold Heap.get? at hGetIn
        exact List.getElem?_eq_some_iff.mp hGetIn |>.1
      have hOutLt : outId.id < st₀.heap.allocs.length := by
        unfold Heap.get? at hGetOut
        exact List.getElem?_eq_some_iff.mp hGetOut |>.1
      have hDisjInTmp : inId ≠ tmpId := fun heq => by
        have : inId.id = tmpId.id := congrArg AllocId.id heq
        dsimp [tmpId] at this; omega
      have hDisjTmpOut : tmpId ≠ outId := fun heq => by
        have : tmpId.id = outId.id := congrArg AllocId.id heq
        dsimp [tmpId] at this; omega
      -- Analyze the loop statement.
      cases hLoopStmt with
      | loop hMw hBnds hStp hIters hLoopBody =>
        -- Extract loop bounds `[lo, hi]` and `step`.
        simp [evalIntExpr, evalExpr, Stmt.loopSerial] at hMw
        rcases hMw with ⟨rfl, rfl⟩
        simp [IntervalExpr.bufBounds, Expr.bufMin, Expr.bufMax,
          evalIntervalExpr, evalIntExpr, evalExpr, Env.lookupBuf, RuntimeVal.asBuf?, Env.set,
          vOut, vTmp, evalBufField, BufferVal.dim, hOut.2.2.1] at hBnds
        rcases hBnds with ⟨rfl, rfl⟩
        simp [evalOptIntExpr, evalIntExpr, evalExpr] at hStp
        rcases hStp with ⟨rfl, rfl⟩
        dsimp only at hIters hLoopBody
        -- Establish initial `ElemLoopInv` right after `allocate tmp`.
        have hInv0 : ElemLoopInv f g inId tmpId outId lo hi step aIn₀ []
            ⟨st₀.heap.allocs ++ [Alloc.empty [⟨lo, hi, 1, DimVal.unfolded⟩] 4 .automatic]⟩ := by
          refine ⟨?_, ?_, ?_⟩
          · simp [Heap.get?, List.getElem?_append_left hInLt]; exact hGetIn
          · exact ⟨Alloc.empty [⟨lo, hi, 1, DimVal.unfolded⟩] 4 .automatic,
              by simp [Heap.get?, tmpId], rfl, rfl, rfl⟩
          · refine ⟨aOut₀, by simp [Heap.get?, List.getElem?_append_left hOutLt]; exact hGetOut,
              hOutAlive, hOutDims, hOutElem, ?_⟩
            intro x _ _ ⟨i, hi', _, _⟩; simp at hi'
        -- Run the loop induction!
        have hInvEnd := elem_loop_iters_sound hRtMul hRtAdd hMulSpec hAddSpec
          hIn hOut rfl rfl rfl rfl hInAlive hInDims hDisjInTmp hDisj hDisjTmpOut _ hInv0 hLoopBody
        obtain ⟨aOutEnd, hAOutEnd, hAOutEndAlive, hAOutEndDims, hAOutEndElem, hAOutEndVals⟩ :=
          hInvEnd.out_live
        -- Show `outId` survives `freeIfAlive tmpId` at `allocate` scope exit!
        have hSt1Out : st₁.heap.get? outId = some aOutEnd := by
          have hFreeEq : st₁.heap = stMid.heap.freeIfAlive tmpId := by
            rw [hOutRes]
          rw [hFreeEq]
          unfold Heap.freeIfAlive
          cases hgetT : stMid.heap.allocs[tmpId.id]? with
          | none => exact hAOutEnd
          | some aT =>
            simp only []
            split
            · have hne : tmpId.id ≠ outId.id := fun heq => hDisjTmpOut (by
                cases outId; exact congrArg AllocId.mk heq)
              simpa [Heap.get?, List.getElem?_set_ne hne] using hAOutEnd
            · exact hAOutEnd
        -- Now prove `OutputsMatchFunctional` (= `EvalFuncGraph`) by exhibiting `valMap`!
        unfold OutputsMatchFunctional EvalFuncGraph
        refine ⟨rfl, rfl, rfl, rfl, ?_⟩
        let inMB := readMathBuf st₀.heap inBuf
        let tmpMB : MathBuf :=
          { rank := 1, elemSize := 4, dims := [], data := fun c => unaryOpSpec f [] [inMB] 0 c }
        let outMB : MathBuf :=
          { rank := 1, elemSize := 4, dims := [], data := fun c => unaryOpSpec g [] [tmpMB] 0 c }
        let valMap : Var → Option MathBuf := fun v =>
          if v == vIn then some inMB
          else if v == vTmp then some tmpMB
          else if v == vOut then some outMB
          else none
        refine ⟨(Env.empty.set vIn (.buf inBuf)).set vOut (.buf outBuf), valMap, ?_, ?_, ?_, ?_, ?_⟩
        · -- `buildSpecEnv` succeeds with the expected external env.
          simp [buildSpecEnv, elementwiseSpec, pure, Except.pure]
        · -- External input matches `valMap`.
          intro idx v b hv hb
          cases idx with
          | zero =>
            simp only [elementwiseSpec, List.map_cons, List.map_nil, List.getElem?_cons_zero,
              Option.some.injEq] at hv hb
            subst hv hb
            simp [valMap, inMB]
          | succ _ => simp [elementwiseSpec] at hv
        · -- No constant buffers in `elementwiseSpec`.
          intro bExpr cb hbMem hcb
          simp [elementwiseSpec, BufferExpr.make] at hbMem
          rcases hbMem with rfl | rfl | rfl <;> simp at hcb
        · -- Both `fMul` and `fAdd` satisfy `FuncSatisfied`.
          intro fn hfn
          simp only [elementwiseSpec, List.mem_cons, List.not_mem_nil, or_false] at hfn
          rcases hfn with rfl | rfl
          · -- `fMul`
            refine ⟨[inMB], rfl, ?_, unaryOpSpec f, [], hOpMul, rfl, ?_⟩
            · intro i inp hi'
              cases i with
              | zero =>
                simp only [List.getElem?_cons_zero, Option.some.injEq] at hi'
                subst hi'
                exact ⟨inMB, by simp [valMap], rfl⟩
              | succ _ => simp at hi'
            · intro j o hj'
              cases j with
              | zero =>
                simp only [List.getElem?_cons_zero, Option.some.injEq] at hj'
                subst hj'
                exact ⟨tmpMB, by simp [valMap, vIn, vTmp], fun _ => rfl⟩
              | succ _ => simp at hj'
          · -- `fAdd`
            refine ⟨[tmpMB], rfl, ?_, unaryOpSpec g, [], hOpAdd, rfl, ?_⟩
            · intro i inp hi'
              cases i with
              | zero =>
                simp only [List.getElem?_cons_zero, Option.some.injEq] at hi'
                subst hi'
                exact ⟨tmpMB, by simp [valMap, vIn, vTmp], rfl⟩
              | succ _ => simp at hi'
            · intro j o hj'
              cases j with
              | zero =>
                simp only [List.getElem?_cons_zero, Option.some.injEq] at hj'
                subst hj'
                exact ⟨outMB, by simp [valMap, vIn, vTmp, vOut], fun _ => rfl⟩
              | succ _ => simp at hj'
        · -- Final output buffer in `st₁.heap` agrees with `outMB` on `outBuf.dims`!
          intro j v om ob hjv hjom hjob
          cases j with
          | zero =>
            simp only [elementwiseSpec, List.getElem?_cons_zero, Option.some.injEq,
              List.map_cons, List.map_nil] at hjv hjom hjob
            subst hjv hjom hjob
            refine ⟨outMB, by simp [valMap, vIn, vTmp, vOut], ?_⟩
            intro c hc
            have h0 := hc 0 ⟨lo, hi, 4, DimVal.unfolded⟩ (by simp [hOut.2.2.1])
            have hxBounds : lo ≤ c.getD 0 0 ∧ c.getD 0 0 ≤ hi := by
              rcases h0 with hst | hbnd
              · simp at hst
              · exact hbnd
            -- By `loopIters_covers_interval`, some `i ∈ iters` covers `c.getD 0 0`!
            obtain ⟨iters', hiters', i, hiMem, hiLo, hiHi⟩ :=
              loopIters_covers_interval (iv := ⟨lo, hi⟩) hstep hxBounds
            rw [hIters] at hiters'
            injection hiters' with hItersEq
            rw [hItersEq] at hAOutEndVals
            have hiRev : i ∈ iters'.reverse ++ [] :=
              List.mem_append_left [] (List.mem_reverse.mpr hiMem)
            have hCell := hAOutEndVals (c.getD 0 0) hxBounds.1 hxBounds.2 ⟨i, hiRev, hiLo, hiHi⟩
            -- Match `outMB.data c` against `(readMathBuf st₁.heap outBuf).data c`.
            have hReadOutFinal : st₁.heap.readBuf outBuf c = aOutEnd.cells [c.getD 0 0] := by
              unfold Heap.readBuf
              have hcont : outBuf.containsCoord c = true := by
                simp only [BufferVal.containsCoord, hOut.2.2.1, List.zipIdx_cons, List.zipIdx_nil,
                  List.all_cons, List.all_nil, Bool.and_true, DimVal.contains, Bool.or_eq_true,
                  Bool.and_eq_true, decide_eq_true_eq]
                right; exact hxBounds
              rw [hcont]
              simp [hOut.1, hSt1Out, hAOutEndAlive, Alloc.read, BufferVal.toAllocCoord,
                hOut.2.2.2, CoordMap.identity, CoordMap.eval, foldCoord, hAOutEndDims,
                DimVal.slotCoord, DimVal.unfolded]
            have hReadInInit : st₀.heap.readBuf inBuf [c.getD 0 0] = aIn₀.cells [c.getD 0 0] :=
              simple1D_readBuf_eq hIn hGetIn hInAlive hInDims hxBounds
            dsimp only [outMB, tmpMB, unaryOpSpec, inMB, readMathBuf]
            rw [hReadOutFinal]
            have hGet0 : [c.getD 0 0].getD 0 0 = c.getD 0 0 := rfl
            rw [hGet0, hReadInInit, hCell, Option.map_map]
            rfl
          | succ _ => simp [elementwiseSpec] at hjv

end Slinky.Examples.Elementwise
