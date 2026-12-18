/-
Backing invariants (`OuterBackingProps`) for buffer descriptors held in a worker's environment,
covering pre-loop buffers (`extOut`, `extIn`, `const`, `live` grown/un-grown), worker-local
allocations, and all Stage-3b alias view constructors (`cropOnly`, `sliceView`, `transposeView`,
`shiftedMakeBuffer`).
-/

module

public import Slinky.Builder.Concurrency.OracleScalarEnv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `OuterBackingProps` & General Combinators -/

/-- Backing invariants for a spec buffer `v`'s uncropped / alias-parent view `b`.
    - `hCM` and `hMutMeta` hold unconditionally (for both `< N₀` outer and `≥ N₀` local buffers),
      so `curDom` can be maintained uniformly on writable worker-local buffers as well.
    - `hOuterView`, `hFold`, `hDiag`, and `hPhysCov` govern outer (`< N₀`) allocations. -/
structure OuterBackingProps (ctx : SimCtx) (N₀ : Nat) (φ : AllocId → Option AllocId)
    (live : LiveMap) (stRaw : RuntimeState) (envRaw : Env) (v : Var) (b : BufferVal) : Prop where
  hOuterView : OuterBufView ctx N₀ φ live stRaw v b
  hCM : CoordMapInRange b
  hExtInRank : ctx.al.forest.findRoot v ∈ ctx.spec.inputs →
    ∀ bn : BufferNode, ctx.ap.findNode? v = some bn → b.rank = bn.expr.dims.length
  hMutMeta : IsMutableRoot ctx v →
    NonBroadcast b ∧ ∀ bn : BufferNode, ctx.ap.findNode? v = some bn → b.rank = bn.expr.dims.length
  hFold : IsMutableRoot ctx v → ctx.al.forest.findRoot v ∉ ctx.spec.outputs →
    ∀ idOpt, b.backing = .alloc idOpt → idOpt.id < N₀ →
    ∀ (d : Nat) (dv : DimVal), b.dims[d]? = some dv →
      dv.foldFactor = ((ctx.al.effectiveDimFoldAt v d).map (·.factor)).getD DimVal.unfolded
  hDiag : IsMutableRoot ctx v → ctx.al.forest.findRoot v ∉ ctx.spec.outputs →
    ctx.al.forest.chainIsDiagonal v = true →
    ∀ idOpt, b.backing = .alloc idOpt → idOpt.id < N₀ →
    ∃ offs : List Int, (b.isEmpty = false → DiagonalCoordMap b offs) ∧
      ∀ (d : Nat) (dv : DimVal), b.dims[d]? = some dv → dv.stride = 1
  hPhysCov : IsMutableRoot ctx v →
    ∀ idOpt, b.backing = .alloc idOpt → idOpt.id < N₀ →
    ∃ pPhys ePhys,
      (match ctx.al.forest.physBoundsOf? v with
       | some bx => some bx
       | none => ctx.fp.rawBoundsAt (ctx.ap.resolved.storeAt v) v) = some pPhys ∧
      evalPureBox ctx.opEnv.exprFns envRaw pPhys = .ok ePhys ∧
      ∀ c : Coord, MathBuf.CoordInOptBox ePhys c → b.ContainsCoord c

theorem outerBackingProps_of_local {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {envRaw : Env} {v : Var} {b : BufferVal}
    (hLoc : ∀ id, b.backing = .alloc id → N₀ ≤ id.id)
    (hCM : CoordMapInRange b)
    (hExtInRank : ctx.al.forest.findRoot v ∈ ctx.spec.inputs →
      ∀ bn : BufferNode, ctx.ap.findNode? v = some bn → b.rank = bn.expr.dims.length)
    (hMutMeta : IsMutableRoot ctx v →
      NonBroadcast b ∧ ∀ bn : BufferNode, ctx.ap.findNode? v = some bn → b.rank = bn.expr.dims.length) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw v b where
  hOuterView := outerBufView_of_local hLoc
  hCM := hCM
  hExtInRank := hExtInRank
  hMutMeta := hMutMeta
  hFold _ _ idOpt hBk hLt := absurd hLt (Nat.not_lt_of_ge (hLoc idOpt hBk))
  hDiag _ _ _ idOpt hBk hLt := absurd hLt (Nat.not_lt_of_ge (hLoc idOpt hBk))
  hPhysCov _ idOpt hBk hLt := absurd hLt (Nat.not_lt_of_ge (hLoc idOpt hBk))

/-- Transfer `OuterBackingProps` across ghost environments agreeing on `OkVarAtFoldScope ctx.fp rCur`
    whenever `storeAt v` is an ancestor of `rCur`. -/
theorem outerBackingProps_env_congr {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {envRaw envRaw' : Env} {rCur : LoopRef}
    {v : Var} {b : BufferVal}
    (h : OuterBackingProps ctx N₀ φ live stRaw envRaw v b)
    (hrCur : rCur < ctx.spec.loops.size)
    (hAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt v) rCur)
    (hBuf : (ctx.spec.findBuffer? v).isSome = true)
    (hAg : ∀ w, OkVarAtFoldScope ctx.fp rCur w → envRaw' w = envRaw w) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw' v b where
  hOuterView := h.hOuterView
  hCM := h.hCM
  hExtInRank := h.hExtInRank
  hMutMeta := h.hMutMeta
  hFold := h.hFold
  hDiag := h.hDiag
  hPhysCov hMut idOpt hBk hLt := by
    have hv := ctx.ha.resolved_valid
    obtain ⟨pPhys, ePhys, hPP, hEvP, hCov⟩ := h.hPhysCov hMut idOpt hBk hLt
    have hSafeP : BoxSafe (OkVarAtFoldScope ctx.fp (ctx.ap.resolved.storeAt v)) pPhys := by
      cases hPB : ctx.al.forest.physBoundsOf? v with
      | some bx =>
        rw [hPB, Option.some.injEq] at hPP; subst bx
        have hG := ctx.hal.physBounds_only_grown v (by simp [hPB])
        obtain ⟨n, pB, _, gv⟩ := ctx.hal.grown_valid v hG
        rw [gv.physBounds, Option.some.injEq] at hPB; subst pB
        have hSt := (findNode?_basic ctx.hf gv.findNode).storeAt_eq
        exact hSt ▸ gv.boxSafe
      | none =>
        rw [hPB] at hPP; dsimp only at hPP
        obtain ⟨bExpr, hfb⟩ := Option.isSome_iff_exists.mp hBuf
        have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        have hStLt := LoopNest.Ancestor_lt_size hv.tree_wf hrCur hAnc
        obtain ⟨rb', _, hRB', _, _, _, hSafe, _, _⟩ := ctx.hf.bounds_complete (ctx.ap.resolved.storeAt v) hStLt bExpr hbM.1
        rw [hbM.2, hPP, Option.some.injEq] at hRB'; subst rb'
        exact hSafe
    have hAgSt : ∀ w, OkVarAtFoldScope ctx.fp (ctx.ap.resolved.storeAt v) w → envRaw' w = envRaw w :=
      fun w hw => hAg w (okVarAtFoldScope_mono ctx.ha.spec_eq hAnc hw)
    exact ⟨pPhys, ePhys, hPP, (evalPureBox_agreeOn_foldScope hSafeP hAgSt).trans hEvP, hCov⟩

/-! ### Section 2: Pre-Loop Backing Constructors (from `SimInv` + `ValRel`) -/

private theorem valRel_dims_eq {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    (h : ValRel φ (.buf b1) (.buf b2)) : b1.dims = b2.dims := h.2.1

private theorem valRel_coordMap_eq {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    (h : ValRel φ (.buf b1) (.buf b2)) : b1.coordMap = b2.coordMap := h.2.2.1

private theorem valRel_containsCoord_iff {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    (h : ValRel φ (.buf b1) (.buf b2)) (c : Coord) : b1.ContainsCoord c ↔ b2.ContainsCoord c := by
  unfold BufferVal.ContainsCoord; rw [valRel_dims_eq h]

theorem valRel_nonBroadcast {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    (h : ValRel φ (.buf b1) (.buf b2)) (hNb : NonBroadcast b2) : NonBroadcast b1 := by
  unfold NonBroadcast; rwa [valRel_dims_eq h]

theorem valRel_coordMapInRange {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    (h : ValRel φ (.buf b1) (.buf b2)) (hCM : CoordMapInRange b2) : CoordMapInRange b1 := by
  unfold CoordMapInRange BufferVal.rank; rw [valRel_coordMap_eq h, valRel_dims_eq h]; exact hCM

private theorem valRel_diagonalCoordMap {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    {offs : List Int} (h : ValRel φ (.buf b1) (.buf b2)) (hD : DiagonalCoordMap b2 offs) :
    DiagonalCoordMap b1 offs := by
  rcases hD with ⟨h1, h2, h3⟩
  refine ⟨?_, ?_, ?_⟩
  · rw [valRel_coordMap_eq h]; unfold BufferVal.rank at h1 ⊢; rw [valRel_dims_eq h]; exact h1
  · unfold BufferVal.rank at h2 ⊢; rw [valRel_dims_eq h]; exact h2
  · intro d hd; rw [valRel_coordMap_eq h]; unfold BufferVal.rank at hd; rw [valRel_dims_eq h] at hd
    have h4 := h3 d hd
    have hDimEq : b1.dim d = b2.dim d := by simp [BufferVal.dim, valRel_dims_eq h]
    simpa [hDimEq] using h4

private theorem valRel_isEmpty_eq {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    (h : ValRel φ (.buf b1) (.buf b2)) : b1.isEmpty = b2.isEmpty := by
  unfold BufferVal.isEmpty; rw [valRel_dims_eq h]

private theorem findRoot_of_ext {ctx : SimCtx} {v : Var}
    (h : v ∈ ctx.spec.inputs ∨ v ∈ ctx.spec.outputs ∨ ∃ b, ctx.spec.findBuffer? v = some b ∧ b.constant.isSome = true) :
    ctx.al.forest.parentOf? v = none ∧ ctx.al.forest.findRoot v = v := by
  have hP : ctx.al.forest.parentOf? v = none := by
    cases h0 : ctx.al.forest.parentOf? v with
    | none => rfl
    | some pr =>
      exfalso
      obtain ⟨ch, _, _, _, _, hChF, _, _, _, _, ep⟩ :=
        (ctx.hal.edges_valid v pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp h0)).unpack
      have hB := findNode?_basic ctx.hf hChF
      rcases h with hIn | hOut | ⟨b, hfb, hcb⟩
      · have := hB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr hIn] at this; cases this
      · have := hB.isOutput_eq; rw [ep.child_notOutput, decide_eq_true_eq.mpr hOut] at this; cases this
      · have hEq : ch.expr = b := Option.some.inj
          (((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb)
        have := hB.isConstant_eq; rw [ep.child_notConst, hEq, hcb] at this; cases this
  exact ⟨hP, findRoot_of_parentOf?_none hP⟩

/-- Pre-loop `OuterBackingProps` for an uncropped external output buffer (`ob0`). -/
theorem outerBackingProps_of_valRel_extOut {ctx : SimCtx} {r : LoopRef} {envRaw : Env}
    {live : LiveMap} {done : DonePred} {stRaw : RuntimeState}
    (hSim : SimInv ctx r envRaw live done stRaw)
    {N₀ : Nat} {φ : AllocId → Option AllocId} {j : Nat} {v : Var} {ob0 bOpt : BufferVal}
    (hOut : ctx.spec.outputs[j]? = some v) (hOB : ctx.outBufs[j]? = some ob0)
    (hVR : ValRel φ (.buf bOpt) (.buf ob0)) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw v bOpt := by
  have hv := ctx.ha.resolved_valid
  have hOutMem := List.mem_of_getElem? hOut
  have hObMem := List.mem_of_getElem? hOB
  have hObCM := ctx.extBuf_coordMapInRange ob0 (List.mem_append_right _ hObMem)
  obtain ⟨_, hRootSelf⟩ := findRoot_of_ext (.inr (.inl hOutMem))
  refine
    { hOuterView := outerBufView_of_valRel_extOut hOut hOB hVR (fun _ hc => ⟨rfl, hc, rfl⟩) (Or.inl rfl)
      hCM := valRel_coordMapInRange hVR hObCM
      hExtInRank := fun hIn => absurd (hRootSelf ▸ hIn) (fun h => (List.nodup_append.mp hv.ext_nodup).2.2 v (List.mem_append_right _ h) v hOutMem rfl)
      hMutMeta := fun _ => ⟨valRel_nonBroadcast hVR (ctx.outBuf_nonBroadcast ob0 hObMem), fun bn hbn => by
        have hB := findNode?_basic ctx.hf hbn
        have hfb : ctx.spec.findBuffer? v = some bn.expr :=
          (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩
        unfold BufferVal.rank; rw [valRel_dims_eq hVR]; exact ctx.hOutRank j v bn.expr ob0 hOut hfb hOB⟩
      hFold := fun _ hNO => absurd (hRootSelf.symm ▸ hOutMem) hNO
      hDiag := fun _ hNO => absurd (hRootSelf.symm ▸ hOutMem) hNO
      hPhysCov := fun _ _ _ _ => ?_ }
  obtain ⟨bExpr, hfb, _, _⟩ := hv.outputs_valid v hOutMem
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨bn, hbn, hBnV⟩ := ctx.ha.nodes_complete bExpr hbM.1
  have hSt0 : ctx.ap.resolved.storeAt v = 0 :=
    hbM.2 ▸ hv.storeAt_ext_zero bExpr hbM.1 (.inr (.inl (hbM.2.symm ▸ hOutMem)))
  have hPhysN : ctx.al.forest.physBoundsOf? v = none := by
    cases h0 : ctx.al.forest.physBoundsOf? v with
    | none => rfl
    | some _ =>
      obtain ⟨nG, _, _, gv⟩ := ctx.hal.grown_valid v (ctx.hal.physBounds_only_grown v (by simp [h0]))
      have hEq := Option.some.inj (gv.findNode.symm.trans (hbM.2 ▸ hbn)); subst hEq
      have := hBnV.isOutput_eq; rw [gv.notOutput, decide_eq_true_eq.mpr (hbM.2.symm ▸ hOutMem)] at this; cases this
  obtain ⟨boxR, hBoxR, hEvR⟩ := ctx.ha.rootBounds_extOut v hOutMem bExpr hfb
  obtain ⟨boxR', hBoxR', _, hSafeR, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) bExpr hbM.1
  rw [hbM.2, hBoxR, Option.some.injEq] at hBoxR'; subst boxR'
  have hEvEnv := (evalPureBox_agreeOn_scope hSafeR hSim.hAg0).trans
    (hEvR ctx.hSan (buildSpecEnv_lookupBuf_out hv ctx.outBufs_len ctx.hRootEnv j v ob0 hOut hOB))
  have hObRk := ctx.hOutRank j v bExpr ob0 hOut hfb hOB
  refine ⟨boxR, _, by rw [hPhysN, hSt0]; exact hBoxR, hEvEnv, fun c hc => (valRel_containsCoord_iff hVR c).mpr ?_⟩
  intro d dv hdv
  have hdB : d < bExpr.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; unfold BufferVal.rank at hObRk; omega
  have hC := hc d _ _ (by rw [List.getElem?_map, List.getElem?_range hdB]; rfl)
  rw [show ob0.dim d = dv by simp [BufferVal.dim, List.getD_eq_getElem?_getD, hdv]] at hC
  exact Or.inr ⟨hC.1 dv.min rfl, hC.2 dv.max rfl⟩

/-- Pre-loop `OuterBackingProps` for an external input buffer (`ib`). -/
theorem outerBackingProps_of_valRel_extIn {ctx : SimCtx} {live : LiveMap} {stRaw : RuntimeState}
    {envRaw : Env} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {i : Nat} {v : Var} {ib bOpt : BufferVal}
    (hIn : ctx.spec.inputs[i]? = some v) (hIB : ctx.inBufs[i]? = some ib)
    (hVR : ValRel φ (.buf bOpt) (.buf ib)) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw v bOpt := by
  have hInMem := List.mem_of_getElem? hIn
  obtain ⟨_, hRootSelf⟩ := findRoot_of_ext (.inl hInMem)
  have hNotMut : ¬ IsMutableRoot ctx v := fun hM => hM.1 (hRootSelf.symm ▸ hInMem)
  exact
    { hOuterView := outerBufView_of_valRel_extIn hIn hIB hVR
      hCM := valRel_coordMapInRange hVR (ctx.extBuf_coordMapInRange ib (List.mem_append_left _ (List.mem_of_getElem? hIB)))
      hExtInRank := fun _ bn hbn => by
        have hB := findNode?_basic ctx.hf hbn
        have hfb : ctx.spec.findBuffer? v = some bn.expr :=
          (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩
        unfold BufferVal.rank; rw [valRel_dims_eq hVR]; exact ctx.hInRank i v bn.expr ib hIn hfb hIB
      hMutMeta := fun h => absurd h hNotMut
      hFold := fun h => absurd h hNotMut
      hDiag := fun h => absurd h hNotMut
      hPhysCov := fun h => absurd h hNotMut }

/-- Pre-loop `OuterBackingProps` for a constant buffer (`BufferVal.ofConst cb`). -/
theorem outerBackingProps_of_const {ctx : SimCtx} {live : LiveMap} {stRaw : RuntimeState}
    {envRaw : Env} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {bExpr : BufferExpr} {cb : ConstBuffer} {bOpt : BufferVal}
    (hfb : ctx.spec.findBuffer? bExpr.sym = some bExpr) (hcb : bExpr.constant = some cb)
    (hVR : ValRel φ (.buf bOpt) (.buf (BufferVal.ofConst cb))) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw bExpr.sym bOpt := by
  obtain ⟨_, hRootSelf⟩ := findRoot_of_ext (.inr (.inr ⟨bExpr, hfb, by simp [hcb]⟩))
  have hNotMut : ¬ IsMutableRoot ctx bExpr.sym := fun hM => by
    have := hM.2 bExpr (hRootSelf.symm ▸ hfb); rw [hcb] at this; simp at this
  have hBkConst : ∀ id, bOpt.backing ≠ .alloc id := fun id hBk => by
    have hR := hVR.2.2.2; rw [hBk] at hR; simp [BufferVal.ofConst, BackingRel] at hR
  exact
    { hOuterView := fun id hBk _ => absurd hBk (hBkConst id)
      hCM := valRel_coordMapInRange hVR (coordMapInRange_ofConst cb)
      hExtInRank := fun hIn => by
        obtain ⟨b', hfb', hnc', _⟩ := ctx.ha.resolved_valid.inputs_valid bExpr.sym (hRootSelf ▸ hIn)
        rw [hfb, Option.some.injEq] at hfb'; subst b'; rw [hcb] at hnc'; cases hnc'
      hMutMeta := fun h => absurd h hNotMut
      hFold := fun h => absurd h hNotMut
      hDiag := fun h => absurd h hNotMut
      hPhysCov := fun h => absurd h hNotMut }

/-- Pre-loop `OuterBackingProps` for a live non-grown internal buffer (`info.fullBuf`). -/
theorem outerBackingProps_of_valRel_live {ctx : SimCtx} {r : LoopRef} {envRaw : Env}
    {live : LiveMap} {done : DonePred} {stRaw : RuntimeState}
    (hSim : SimInv ctx r envRaw live done stRaw)
    {N₀ : Nat} {φ : AllocId → Option AllocId} {bExpr : BufferExpr} {info : LiveBufInfo}
    {bOpt : BufferVal}
    (hfb : ctx.spec.findBuffer? bExpr.sym = some bExpr) (hlive : live bExpr.sym = some info)
    (hNotGrown : bExpr.sym ∉ ctx.al.forest.wasGrown)
    (hVR : ValRel φ (.buf bOpt) (.buf info.fullBuf)) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw bExpr.sym bOpt := by
  have hv := ctx.ha.resolved_valid
  have hLP := hSim.hLiveProps bExpr info hfb hlive
  have hPhysN : ctx.al.forest.physBoundsOf? bExpr.sym = none :=
    Option.eq_none_iff_forall_ne_some.mpr fun _ h0 => hNotGrown (ctx.hal.physBounds_only_grown bExpr.sym (by simp [h0]))
  refine
    { hOuterView := outerBufView_of_valRel_live hSim hfb hlive hVR hLP.hFullToRoot hLP.hFullBacking
      hCM := valRel_coordMapInRange hVR hLP.hFullCM
      hExtInRank := fun hIn bn hbn => by
        have hB := findNode?_basic ctx.hf hbn
        have hEq : bn.expr = bExpr := Option.some.inj
          (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb)
        cases hR : hLP.hRoot with
        | internal _ _ _ hInt => exact absurd (hLP.hRootSym ▸ hIn) (by
            have hm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hInt.findBuffer; rw [← hm.2]; exact hInt.isInternal.notInput)
        | extOut _ _ hEO => exact absurd (hLP.hRootSym ▸ hIn) (fun h =>
            (List.nodup_append.mp hv.ext_nodup).2.2 _ (List.mem_append_right _ h) _ (List.mem_of_getElem? hEO.output_at) rfl)
        | extIn _ _ hEI => unfold BufferVal.rank; rw [valRel_dims_eq hVR, hEq]; exact hEI.full_rank
        | constBuf rb _ hCB =>
          obtain ⟨rb', hfb', hnc', _⟩ := hv.inputs_valid _ (hLP.hRootSym ▸ hIn)
          rw [hCB.findBuffer, Option.some.injEq] at hfb'; subst rb'; rw [hCB.constant_eq] at hnc'; cases hnc'
      hMutMeta := fun hMut => by
        have hM := hLP.hMutable (hLP.hRootSym ▸ hMut.1) (hLP.hRootSym ▸ hMut.2)
        refine ⟨valRel_nonBroadcast hVR hM.full_nonBroadcast, fun bn hbn => ?_⟩
        have hB := findNode?_basic ctx.hf hbn
        have hEq : bn.expr = bExpr := Option.some.inj
          (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb)
        unfold BufferVal.rank; rw [valRel_dims_eq hVR, hEq]; exact hM.full_rank
      hFold := fun hMut hNO _ _ _ d dv hdv => by
        have hM := hLP.hMutable (hLP.hRootSym ▸ hMut.1) (hLP.hRootSym ▸ hMut.2)
        rw [valRel_dims_eq hVR] at hdv
        exact hM.full_foldFactor (hLP.hRootSym ▸ hNO) d dv hdv
      hDiag := fun hMut hNO hD _ _ _ => by
        have hM := hLP.hMutable (hLP.hRootSym ▸ hMut.1) (hLP.hRootSym ▸ hMut.2)
        obtain ⟨offs, _, hDiag, hStr⟩ := hM.diag_valid (hLP.hRootSym ▸ hNO) hD
        exact ⟨offs, fun hNE => valRel_diagonalCoordMap hVR (hDiag (valRel_isEmpty_eq hVR ▸ hNE)),
          fun d dv hdv => hStr d dv (valRel_dims_eq hVR ▸ hdv)⟩
      hPhysCov := fun hMut _ _ _ => by
        have hM := hLP.hMutable (hLP.hRootSym ▸ hMut.1) (hLP.hRootSym ▸ hMut.2)
        obtain ⟨allocBox, eAllocBox, hAB, hEvAB, hCont, _⟩ := hM.allocBox_ok
        exact ⟨allocBox, eAllocBox, by rw [hPhysN]; exact hAB, hEvAB,
          fun c hc => (valRel_containsCoord_iff hVR c).mpr ((hCont c).mpr hc)⟩ }

/-- Pre-loop `OuterBackingProps` for a live grown internal root buffer (`info.sharedBuf`). -/
theorem outerBackingProps_of_valRel_live_shared {ctx : SimCtx} {r : LoopRef} {envRaw : Env}
    {live : LiveMap} {done : DonePred} {stRaw : RuntimeState}
    (hSim : SimInv ctx r envRaw live done stRaw)
    {N₀ : Nat} {φ : AllocId → Option AllocId} {bExpr : BufferExpr} {info : LiveBufInfo}
    {bOpt : BufferVal}
    (hfb : ctx.spec.findBuffer? bExpr.sym = some bExpr) (hlive : live bExpr.sym = some info)
    (hGrown : bExpr.sym ∈ ctx.al.forest.wasGrown)
    (hVR : ValRel φ (.buf bOpt) (.buf info.sharedBuf)) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw bExpr.sym bOpt := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨b', hfb', hInt, _⟩ := hSim.hLiveSound bExpr.sym info hlive
  rw [hfb, Option.some.injEq] at hfb'; subst b'
  have hLP := hSim.hLiveProps bExpr info hfb hlive
  obtain ⟨_, _, _, gv⟩ := ctx.hal.grown_valid bExpr.sym hGrown
  have hSelfRoot : bExpr.sym = info.rootSym := by
    rw [hLP.hRootSym, findRoot_of_parentOf?_none gv.unaliased]
  cases hR : hLP.hRoot with
  | extOut _ _ hEO => exact absurd (List.mem_of_getElem? (hSelfRoot ▸ hEO.output_at)) hInt.notOutput
  | extIn _ _ hEI => exact absurd (List.mem_of_getElem? (hSelfRoot ▸ hEI.input_at)) hInt.notInput
  | constBuf rb _ hCB =>
    have hEq := Option.some.inj ((hSelfRoot ▸ hCB.findBuffer).symm.trans hfb); subst rb
    have := hInt.notConst; rw [hCB.constant_eq] at this; cases this
  | internal rb rInfo idRaw hIR =>
    have hrI := hIR.self_rInfo_eq hSelfRoot; subst rInfo
    have hrbEq := Option.some.inj ((hSelfRoot ▸ hIR.findBuffer).symm.trans hfb); subst rb
    obtain ⟨_, pBox, ePBox, _, _, hPB, hEvPB, hDomPB, _⟩ := hIR.self_grown hSelfRoot hGrown
    have hShCM : CoordMapInRange info.sharedBuf := fun ae hae p hp => by
      rw [hIR.sharedBuf_coordMap] at hae; simp only [CoordMap.identity, List.mem_map, List.mem_range] at hae
      rcases hae with ⟨d, hd, rfl⟩; simp only [AxisExpr.var, List.mem_singleton] at hp
      subst p; exact hIR.sharedBuf_rank ▸ hd
    have hRootInfo : OuterRootInfo ctx live stRaw (ctx.al.forest.findRoot bExpr.sym) idRaw info.sharedBuf := by
      rw [findRoot_of_parentOf?_none gv.unaliased]
      exact .internal bExpr info gv.unaliased hfb hInt hlive hIR.rInfo_rootBacking_eq rfl hIR.id_ge
    refine
      { hOuterView := fun idOpt hBkOpt _ => by
          have hBkR := hVR.2.2.2; rw [hBkOpt, hIR.sharedBuf_backing] at hBkR
          refine ⟨idRaw, info.sharedBuf, id, hBkR, hRootInfo,
            (findRoot_of_parentOf?_none gv.unaliased).symm ▸ .refl bExpr.sym, fun c hc => ?_⟩
          exact ⟨(valRel_containsCoord_iff hVR c).mp hc, by simp [BufferVal.toAllocCoord, valRel_coordMap_eq hVR]⟩
        hCM := valRel_coordMapInRange hVR hShCM
        hExtInRank := fun hIn => absurd (findRoot_of_parentOf?_none gv.unaliased ▸ hIn) hInt.notInput
        hMutMeta := fun _ => ⟨valRel_nonBroadcast hVR hIR.sharedBuf_nonBroadcast, fun bn hbn => by
          have hB := findNode?_basic ctx.hf hbn
          have hEq : bn.expr = bExpr := Option.some.inj
            (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb)
          unfold BufferVal.rank; rw [valRel_dims_eq hVR, hEq]; exact hIR.sharedBuf_rank⟩
        hFold := fun _ _ _ _ _ d dv hdv => by
          rw [valRel_dims_eq hVR, hIR.sharedBuf_dims] at hdv
          rw [(hIR.allocDims_props d dv hdv).2, ctx.al.effectiveDimFoldAt_root d gv.unaliased]
        hDiag := fun _ _ _ _ _ _ => by
          refine ⟨List.replicate info.sharedBuf.rank 0, fun _ =>
            valRel_diagonalCoordMap hVR (diagonalCoordMap_identity info.sharedBuf (hIR.sharedBuf_rank.symm ▸ hIR.sharedBuf_coordMap)),
            fun d dv hdv => (hIR.allocDims_props d dv (hIR.sharedBuf_dims ▸ valRel_dims_eq hVR ▸ hdv)).1⟩
        hPhysCov := fun _ _ _ _ => ⟨pBox, ePBox, by simp [hPB], hEvPB,
          fun c hc => (valRel_containsCoord_iff hVR c).mpr ((hDomPB c).mpr hc)⟩ }

/-! ### Section 3: Shared Private Helpers for Stage-3b Alias Views -/

theorem findRoot_has_node_conc (ctx : SimCtx) {v : Var} (hBuf : (ctx.spec.findBuffer? v).isSome = true) :
    ∃ rb rn, ctx.spec.findBuffer? (ctx.al.forest.findRoot v) = some rb ∧
      ctx.ap.findNode? (ctx.al.forest.findRoot v) = some rn ∧
      rb ∈ ctx.spec.buffers ∧ rb.sym = ctx.al.forest.findRoot v ∧
      rn.isInput = decide (rb.sym ∈ ctx.spec.inputs) ∧ rn.isConstant = rb.constant.isSome := by
  have hv := ctx.ha.resolved_valid
  have hFuel : ∀ (fuel : Nat) (w : Var), (ctx.spec.findBuffer? w).isSome = true →
      (ctx.spec.findBuffer? (ctx.al.forest.findRootFuel fuel w)).isSome = true := by
    intro fuel; induction fuel with
    | zero => exact fun _ h => h
    | succ _ ih =>
      intro w hw; unfold AliasForest.findRootFuel
      cases hp : ctx.al.forest.parentOf? w with
      | none => exact hw
      | some pr =>
        obtain ⟨_, pa0, _, _, _, _, hPa0F, _, _, _, _⟩ :=
          (ctx.hal.edges_valid w pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hp)).unpack
        have hB0 := findNode?_basic ctx.hf hPa0F
        exact ih pr.1 (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB0.expr_mem, hB0.expr_sym_eq⟩]; rfl)
  obtain ⟨rb, hfrb⟩ := Option.isSome_iff_exists.mp (hFuel _ v hBuf)
  have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
  obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
  have hSymR : rb.sym = ctx.al.forest.findRoot v := hrbM.2
  exact ⟨rb, rn, hfrb, hSymR ▸ hRnF, hrbM.1, hSymR, hRnV.isInput_eq, hRnV.isConstant_eq⟩

private theorem isMutableRoot_edge_iff {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf) :
    IsMutableRoot ctx c ↔ IsMutableRoot ctx p := by
  have hR := (ctx.hal.acyclic c p tr hEdge).2
  simp only [IsMutableRoot, hR]

private theorem notMut_of_noCrop_true {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hNc : (match tr.emitKind with | .cropOnly nc => nc = true | .transposeView _ nc => nc = true | _ => False)) :
    ¬ IsMutableRoot ctx c := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, pa, _, _, _, _, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  have hPaB := findNode?_basic ctx.hf hPaF
  obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx (v := p)
    (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩]; rfl)
  intro hMut
  have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
  have hRnNI : rn.isInput = false := hRnI.trans (decide_eq_false (hrbSym.symm ▸ hMutP.1))
  have hRnNC : rn.isConstant = false := by
    rw [hRnC]; have := hMutP.2 rb hfrb; cases h1 : rb.constant <;> simp [h1] at this ⊢
  have hF := (ep.mutRootProps rn hRnF hRnNI hRnNC).noCrop_false
  cases hEt : tr.emitKind with
  | cropOnly nc => rw [hEt] at hNc hF; dsimp only at hNc hF; rw [hNc] at hF; cases hF
  | transposeView _ nc => rw [hEt] at hNc hF; dsimp only at hNc hF; rw [hNc] at hF; cases hF
  | sliceView _ => rw [hEt] at hNc; exact False.elim hNc
  | shiftedMakeBuffer _ _ => rw [hEt] at hNc; exact False.elim hNc

private theorem aliasEdge_offsets_allZero_sanEnv {ctx : SimCtx} {tr : AliasTransform}
    (hZ : tr.offsets.all isConstZero = true) :
    tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok (List.replicate tr.offsets.length 0) := by
  suffices ∀ xs : List Expr, xs.all isConstZero = true →
      xs.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok (List.replicate xs.length 0) from this tr.offsets hZ
  intro xs; induction xs with
  | nil => intro _; rfl
  | cons e rest ih =>
    intro hA
    simp only [List.all_cons, Bool.and_eq_true] at hA
    simp [List.mapM_cons, isConstZero_evalPureInt hA.1, ih hA.2, bind, Except.bind, pure, Except.pure, List.replicate_succ]

private theorem aliasEdge_slice_allNone_sanEnv {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    {ch pa : BufferNode} {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (ep : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest c p tr ch pa sf sinp o)
    (hNotSl : ∀ slices, tr.emitKind ≠ .sliceView slices) :
    (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) =
      .ok (List.replicate tr.outputSlice.length none) := by
  have hAll : tr.outputSlice.all Option.isNone = true := by
    cases hFwd : tr.isForward with
    | true => rw [ctx.hal.forward_outputSlice_nil c p tr hEdge hFwd]; rfl
    | false => rw [ep.bwd_outputSlice_eq hFwd]; exact ep.bwd_noSlice_unless_sliceView hFwd hNotSl
  suffices ∀ xs : List (Option Expr), xs.all Option.isNone = true →
      (xs.mapM fun s? => match s? with
        | none => (.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) =
        .ok (List.replicate xs.length none) from this tr.outputSlice hAll
  intro xs; induction xs with
  | nil => intro _; rfl
  | cons s? rest ih =>
    intro hA
    cases s? with
    | some _ => simp at hA
    | none =>
      simp only [List.all_cons, Option.isNone_none, Bool.true_and] at hA
      simp [List.mapM_cons, ih hA, bind, Except.bind, pure, Except.pure, List.replicate_succ]

private theorem chainIsDiagonalFuel_mono_conc {af : AliasForest} :
    ∀ {k : Nat} {v : Var}, af.chainIsDiagonalFuel k v = true → af.chainIsDiagonalFuel (k + 1) v = true
  | 0, _, h => by simp [AliasForest.chainIsDiagonalFuel] at h
  | k + 1, v, h => by
    simp only [AliasForest.chainIsDiagonalFuel] at h ⊢
    cases hP : af.parentOf? v with
    | none => rfl
    | some pr =>
      rw [hP] at h; dsimp only at h ⊢
      cases hEt : pr.2.emitKind <;> rw [hEt] at h <;> first | exact chainIsDiagonalFuel_mono_conc h | cases h

private theorem list_mapM_congr_exc {α β ε : Type} {f g : α → Except ε β} :
    ∀ {xs : List α}, (∀ x ∈ xs, f x = g x) → xs.mapM f = xs.mapM g
  | [], _ => rfl
  | x :: _, h => by simp only [List.mapM_cons, h x List.mem_cons_self, list_mapM_congr_exc (fun y hy => h y (List.mem_cons_of_mem _ hy))]

private theorem root_unfolded_of_not_shifted {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hNotSh : ∀ offs inh, tr.emitKind ≠ .shiftedMakeBuffer offs inh)
    (hMut : IsMutableRoot ctx c) :
    hasAnyFold ctx.fp (ctx.al.forest.findRoot c) = false ∧
    (∀ d, ctx.al.effectiveDimFoldAt c d = none) ∧
    (∀ d, ctx.al.effectiveDimFoldAt p d = none) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, pa, _, _, _, _, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  have hPaB := findNode?_basic ctx.hf hPaF
  obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx (v := p)
    (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩]; rfl)
  have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
  have hRnNI : rn.isInput = false := hRnI.trans (decide_eq_false (hrbSym.symm ▸ hMutP.1))
  have hRnNC : rn.isConstant = false := by
    rw [hRnC]; have := hMutP.2 rb hfrb; cases h1 : rb.constant <;> simp [h1] at this ⊢
  have hUnfP : hasAnyFold ctx.fp (ctx.al.forest.findRoot p) = false := by
    cases h0 : hasAnyFold ctx.fp (ctx.al.forest.findRoot p) with
    | false => rfl
    | true =>
      obtain ⟨offs, inh, hEq⟩ := (ep.mutRootProps rn hRnF hRnNI hRnNC).rootFold_shifted h0
      exact absurd hEq (hNotSh offs inh)
  have hUnfC : hasAnyFold ctx.fp (ctx.al.forest.findRoot c) = false := by
    rw [(ctx.hal.acyclic c p tr hEdge).2]; exact hUnfP
  exact ⟨hUnfC, fun d => ctx.al.effectiveDimFoldAt_none_of_unfolded ctx.hal d hUnfC,
    fun d => ctx.al.effectiveDimFoldAt_none_of_unfolded ctx.hal d hUnfP⟩

private theorem aliasEdge_not_diag_of_sliceOrTranspose {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hKind : (∃ sl, tr.emitKind = .sliceView sl) ∨ (∃ perm nc, tr.emitKind = .transposeView perm nc)) :
    ctx.al.forest.chainIsDiagonal c = false := by
  have hPar := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge
  have hLen := List.length_pos_of_mem hEdge
  unfold AliasForest.chainIsDiagonal
  cases hL : ctx.al.forest.parentOf.length with
  | zero => omega
  | succ k =>
    unfold AliasForest.chainIsDiagonalFuel; rw [hPar]; dsimp only
    rcases hKind with ⟨sl, hEq⟩ | ⟨perm, nc, hEq⟩ <;> rw [hEq]

private theorem coordMapInRange_transpose_any (b : BufferVal) (perm : List (Option Nat)) :
    CoordMapInRange (b.transpose perm) := by
  intro ae hae p hp
  unfold BufferVal.transpose at hae ⊢
  dsimp only at hae ⊢
  rcases List.mem_map.mp hae with ⟨ae0, _, rfl⟩
  unfold AxisExpr.composeTranspose at hp
  set finalDims := dropTrailingBroadcasts (perm.map fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast)
  set effPerm := perm.take finalDims.length
  have hEffLen : effPerm.length ≤ finalDims.length := List.length_take_le _ _
  change p.1 < finalDims.length
  suffices ∀ (ts : List (Nat × Int)) (acc : AxisExpr), (∀ q ∈ acc.terms, q.1 < finalDims.length) →
      ∀ q ∈ (ts.foldl (fun acc (k, s) =>
        let m := (effPerm.zipIdx).filterMap fun (p0, newIdx) => if p0 == some k then some (newIdx, s) else none
        if m.isEmpty then { acc with offset := acc.offset + s * (fun k => let dk := b.dim k; if dk.stride == 0 || dk.foldFactor > 0 then 0 else dk.min) k }
        else { acc with terms := acc.terms ++ m }) acc).terms, q.1 < finalDims.length from
    this ae0.terms ⟨ae0.offset, []⟩ (fun _ h => by simp at h) p hp
  intro ts; induction ts with
  | nil => exact fun _ h => h
  | cons t _ ih =>
    intro acc hacc; rcases t with ⟨k, s⟩; simp only [List.foldl_cons]; apply ih; split
    · exact hacc
    · intro q hq; rcases List.mem_append.mp hq with h1 | h2
      · exact hacc q h1
      · rcases List.mem_filterMap.mp h2 with ⟨⟨p0, idx⟩, hmem, hEq⟩
        split at hEq <;> [skip; cases hEq]
        simp only [Option.some.injEq] at hEq; subst q
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmem
        have : j < effPerm.length := by simpa using hj
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgj; omega

private theorem mapChildBoxToParent_go_mem_ok_conc {fnEnv : PureExprEnv} {ρ : Env} {childBox : BoxExpr}
    (hChild : ∀ j < childBox.length, ∃ oi, evalPureInterval fnEnv ρ (childBox.getD j IntervalExpr.all) = .ok oi) :
    ∀ (k ci : Nat) (ss : List (Option Expr)), (∀ s? ∈ ss, ∀ e, s? = some e → ∃ v, evalPureInt fnEnv ρ e = .ok v) →
      ci + (k - ss.countP Option.isSome) ≤ childBox.length → ss.length ≤ k →
      ∀ iv ∈ mapChildBoxToParent.go childBox k ss ci, ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi
  | 0, _, _, _, _, _, _, h => by simp [mapChildBoxToParent.go] at h
  | m + 1, ci, [], _, hCi, _, iv, h => by
    rcases List.mem_cons.mp h with rfl | h'
    · exact hChild ci (by simp at hCi; omega)
    · exact mapChildBoxToParent_go_mem_ok_conc hChild m (ci + 1) [] (by simp) (by simp at hCi ⊢; omega) (by simp) iv h'
  | m + 1, ci, some se :: sr, hSS, hCi, hLen, iv, h => by
    rcases List.mem_cons.mp h with rfl | h'
    · obtain ⟨v, hv⟩ := hSS _ List.mem_cons_self se rfl
      exact ⟨(some v, some v), by simp [IntervalExpr.point, evalPureInterval, hv, Except.map, bind, Except.bind]⟩
    · exact mapChildBoxToParent_go_mem_ok_conc hChild m ci sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx)) (by simp at hCi; omega) (by simp at hLen; omega) iv h'
  | m + 1, ci, none :: sr, hSS, hCi, hLen, iv, h => by
    have := List.countP_le_length (p := Option.isSome) (l := sr)
    rcases List.mem_cons.mp h with rfl | h'
    · exact hChild ci (by simp at hCi hLen; omega)
    · exact mapChildBoxToParent_go_mem_ok_conc hChild m (ci + 1) sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx)) (by simp at hCi hLen; omega) (by simp at hLen; omega) iv h'

/-- Key bounds-containment bridge (independent of `SimInv`!): for any mutable-rooted Stage-3b
    alias edge `(childSym, parentSym, tr)` where `baseBuf` has an outer `< N₀` allocation satisfying
    `OuterBackingProps`, coordinates in `childSym`'s `rawBoundsAt rCur` map under `evalEdgeMap`
    into `baseBuf`. -/
private theorem aliasChild_cMap_in_outerBase {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {envRaw : Env}
    {c p : Var} {tr : AliasTransform} {pa : BufferNode} {baseBuf : BufferVal} {idOpt : AllocId}
    (hrCur : rCur < ctx.spec.loops.size)
    (hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns rCur envRaw)
    (hAg0 : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → envRaw w = ctx.sanEnv w)
    (hStEq : ctx.ap.resolved.storeAt c = rCur)
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hPaF : ctx.ap.findNode? p = some pa)
    (hPar : OuterBackingProps ctx N₀ φ live stRaw envRaw p baseBuf)
    (hMut : IsMutableRoot ctx c)
    (hBk : baseBuf.backing = .alloc idOpt) (hLt : idOpt.id < N₀)
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals)
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hChildB : ctx.fp.rawBoundsAt rCur c = some childBox)
    (hEvChild : evalPureBox ctx.opEnv.exprFns envRaw childBox = .ok eChild) :
    ∀ coord : Coord, MathBuf.CoordInOptBox eChild coord →
      baseBuf.ContainsCoord (evalEdgeMap tr pa.expr.dims.length offVals sliceVals coord) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa', _, _, _, hChF, hPaF', _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
  have hChB := findNode?_basic ctx.hf hChF
  have hPaB := findNode?_basic ctx.hf hPaF
  have hChNotIn : ch.expr.sym ∉ ctx.spec.inputs := fun hIn => by
    have := hChB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr (hChB.expr_sym_eq ▸ hIn)] at this; cases this
  have hAncPS : ctx.spec.loops.Ancestor pa.storeAt rCur := (hChB.storeAt_eq.trans hStEq) ▸ ep.storeAt_anc
  have hParStLt := LoopNest.Ancestor_lt_size hv.tree_wf hrCur hAncPS
  obtain ⟨childAtPar, eChildAtPar, hChildAtPar, hEvChildAtPar, hSubAtPar⟩ :=
    rawBounds_to_anc_any ctx.hf hChB.expr_mem hChNotIn hrCur hAncPS hAncLV (hChB.expr_sym_eq.symm ▸ hChildB) hEvChild
  obtain ⟨childAtPar', _, hCAP', _, hCAPLen, _, _, _, _⟩ :=
    ctx.hf.bounds_complete pa.storeAt hParStLt ch.expr hChB.expr_mem
  rw [hChildAtPar, Option.some.injEq] at hCAP'; subst childAtPar'
  have hOffEnv := (list_mapM_congr_exc fun e he => evalPureInt_agreeOn_scope (ep.offsets_safe e he) hAg0).trans hOffM
  have hSlEnv : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns envRaw e).map some) = .ok sliceVals :=
    (list_mapM_congr_exc fun s? hs => by
      cases s? with
      | none => rfl
      | some e => dsimp only; rw [evalPureInt_agreeOn_scope (ep.outputSlice_safe _ hs e rfl) hAg0]).trans hSlM
  have hEkV := ep.emitKind_valid
  have hEkMap : match tr.emitKind with
      | .cropOnly _ => pa.expr.dims.length ≤ childAtPar.length
      | .sliceView sl => sl = tr.outputSlice ∧ sl.length ≤ pa.expr.dims.length ∧ pa.expr.dims.length ≤ childAtPar.length + sl.countP Option.isSome
      | .transposeView perm _ => ∀ pd < pa.expr.dims.length, ∀ cd, (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < childAtPar.length
      | .shiftedMakeBuffer offs _ => offs = tr.offsets ∧ pa.expr.dims.length ≤ childAtPar.length ∧
          pa.expr.dims.length ≤ tr.offsets.length ∧ ∀ off ∈ tr.offsets, isPureExpr off = true := by
    cases hEt : tr.emitKind with
    | cropOnly _ => simp only [AliasEdgeEmitKindValid, hEt] at hEkV; rw [hCAPLen, hEkV.rank_eq]
    | sliceView _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; have := hEkV.rank_add
      exact ⟨hEkV.slices_eq.trans (ep.bwd_outputSlice_eq hEkV.isBackward).symm, hEkV.slices_len_le, by rw [hCAPLen]; omega⟩
    | transposeView perm _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; intro _ _ cd hF
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hF)
      have : j < perm.length := by simpa using hj
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgj
      have := (isBijectivePerm_props hEkV.bijective).1; rw [hCAPLen]; omega
    | shiftedMakeBuffer _ _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV
      exact ⟨hEkV.offs_eq, by rw [hCAPLen, hEkV.rank_eq], by rw [ep.offsets_len, hEkV.rank_eq], fun off hoff => (ep.offsets_safe off hoff).1⟩
  obtain ⟨eMapped, hEvMap⟩ : ∃ eMapped, evalPureBox ctx.opEnv.exprFns envRaw (mapChildBoxToParent tr childAtPar pa.expr.dims.length) = .ok eMapped := by
    cases hEt : tr.emitKind with
    | cropOnly _ | transposeView _ _ =>
      exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h) (by simpa [hEt] using hEkMap) hEvChildAtPar hOffEnv
    | shiftedMakeBuffer _ _ =>
      exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h)
        (by simp only [hEt] at hEkMap ⊢; exact ⟨hEkMap.2.1, hEkMap.1, hEkMap.2.2⟩) hEvChildAtPar hOffEnv
    | sliceView sl =>
      simp only [hEt] at hEkMap; unfold mapChildBoxToParent; simp only [hEt]
      apply evalPureBox_of_getElem?_ok; intro _ iv hd
      refine mapChildBoxToParent_go_mem_ok_conc (fun j hj => by
        obtain ⟨oi, _, hEv⟩ := (evalPureBox_getElem?_ok hEvChildAtPar).2 j childAtPar[j] (List.getElem?_eq_getElem hj)
        exact ⟨oi, by simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using hEv⟩)
        pa.expr.dims.length 0 sl ?_ (by omega) hEkMap.2.1 iv (List.mem_of_getElem? hd)
      intro _ hs? e he; subst he; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs?
      obtain ⟨hLenSE, hAllSE⟩ := mapM_except_eq_ok_iff.mp hSlEnv
      have hkV : k < sliceVals.length := by rw [← hEkMap.1] at hLenSE; omega
      have hIt := hAllSE k (some e) sliceVals[k] (by rw [← hEkMap.1, List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkV)
      cases hEv : evalPureInt ctx.opEnv.exprFns envRaw e with | error _ => simp [hEv, Except.map] at hIt | ok v => exact ⟨v, rfl⟩
  have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
  obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx (v := p)
    (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩]; rfl)
  have hRnNI : rn.isInput = false := hRnI.trans (decide_eq_false (hrbSym.symm ▸ hMutP.1))
  have hRnNC : rn.isConstant = false := by
    rw [hRnC]; have := hMutP.2 rb hfrb; cases h1 : rb.constant <;> simp [h1] at this ⊢
  obtain ⟨parOrig, _, hParOrig, _, _, _, _, _, _⟩ := ctx.hf.bounds_complete pa.storeAt hParStLt pa.expr hPaB.expr_mem
  rw [hPaB.expr_sym_eq] at hParOrig
  obtain ⟨pPhys, ePPhys, hPPhys, hEvPPhys, hCovP⟩ := hPar.hPhysCov hMutP idOpt hBk hLt
  have hPPhysEq : (match ctx.al.forest.physBoundsOf? p with | some bx => bx | none => parOrig) = pPhys := by
    cases h0 : ctx.al.forest.physBoundsOf? p with
    | some bx => rw [h0, Option.some.injEq] at hPPhys; exact hPPhys
    | none => rw [h0, ← hPaB.storeAt_eq, hParOrig, Option.some.injEq] at hPPhys; exact hPPhys
  have hBndRel := (ep.mutRootProps rn hRnF hRnNI hRnNC).boundsProps childAtPar parOrig (hChB.expr_sym_eq ▸ hChildAtPar) hParOrig
  intro coord hCoord
  exact hCovP _ (hBndRel.covers_phys pPhys hPPhysEq ctx.opEnv.exprFns envRaw eMapped ePPhys hEvMap hEvPPhys _
    (mapChildBoxToParent_eval hEvChildAtPar hEvMap hOffEnv hSlEnv hEkMap (hSubAtPar coord hCoord)))

private theorem edge_child_physBounds_none {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf) : ctx.al.forest.physBoundsOf? c = none :=
  Option.eq_none_iff_forall_ne_some.mpr fun _ h0 => by
    have hG := ctx.hal.physBounds_only_grown c (by simp [h0])
    have hNG := (ctx.hal.edges_valid c p tr hEdge).child_notGrown
    unfold AliasForest.isGrown at hNG; simp [hG] at hNG

private theorem cropBuffer_edge_dims_props {b : BufferVal} {eChild : List (Option Int × Option Int)}
    {r : Nat} (hNb : NonBroadcast b) (hRk : b.rank = r) (hLen : eChild.length = r) :
    (∀ coord : Coord, (b.cropBuffer eChild).ContainsCoord coord ↔ b.ContainsCoord coord ∧ MathBuf.CoordInOptBox eChild coord) ∧
    (∀ coord : Coord, (b.cropBuffer eChild).ContainsCoord coord → (b.cropBuffer eChild).backing = b.backing) ∧
    NonBroadcast (b.cropBuffer eChild) ∧ (b.cropBuffer eChild).rank = r := by
  have hStr : ∀ (d : Nat) (lo? hi? : Option Int), eChild[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (b.dim d).stride ≠ 0 := fun d _ _ hd _ => by
    have hdB : d < b.dims.length := by have := (List.getElem?_eq_some_iff.mp hd).1; unfold BufferVal.rank at hRk; omega
    simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdB, Option.getD_some]
    exact hNb _ (List.getElem_mem hdB)
  obtain ⟨hCont, hBk⟩ := cropBuffer_containsCoord_and_backing (le_of_eq (hLen.trans hRk.symm)) hStr
  exact ⟨hCont, hBk, cropBuffer_nonBroadcast hNb eChild, (cropBuffer_rank b eChild).trans hRk⟩

private theorem evalEdgeMap_id_eq {tr : AliasTransform} {r : Nat}
    (hEk : ∃ nc, tr.emitKind = .cropOnly nc) (c : Coord) :
    evalEdgeMap tr r (List.replicate r 0) (List.replicate tr.outputSlice.length none) c = canonCoord r c := by
  rcases hEk with ⟨nc, hEq⟩
  unfold evalEdgeMap canonCoord; rw [hEq]

private theorem exists_containsCoord_of_ne {b : BufferVal} (hNb : NonBroadcast b) (h : b.isEmpty = false) :
    ∃ c : Coord, b.ContainsCoord c := by
  by_contra hNo; push Not at hNo; rw [(isEmpty_iff_no_coord hNb).mpr hNo] at h; cases h

/-! ### Section 4: Stage-3b Alias-View Backing Constructors -/

/-- Stage-3b constructor 1: `.cropOnly true` (`viewBuf = baseBuf`, external-read-only root). -/
theorem outerBackingProps_cropOnly_noCrop {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {envRaw : Env}
    {c p : Var} {tr : AliasTransform} {baseBuf : BufferVal}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .cropOnly true)
    (hPar : OuterBackingProps ctx N₀ φ live stRaw envRaw p baseBuf) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw c baseBuf := by
  obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  have hNotMut := notMut_of_noCrop_true hEdge (by simp [hEk])
  have hOffM := aliasEdge_offsets_allZero_sanEnv (ctx := ctx) hEkV.offsets_zero
  have hSlM := aliasEdge_slice_allNone_sanEnv hEdge ep (fun _ h => by rw [hEk] at h; cases h)
  have hOffLen : tr.offsets.length = pa.expr.dims.length := ep.offsets_len.trans hEkV.rank_eq
  let eF : Coord → Coord := evalEdgeMap tr pa.expr.dims.length
    (List.replicate tr.offsets.length 0) (List.replicate tr.outputSlice.length none)
  have hEdgeRel : EdgeMapRel ctx c p tr eF :=
    ⟨(parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge, pa, _, _, hPaF, hOffM, hSlM, fun _ => rfl⟩
  have hRootEq := (ctx.hal.acyclic c p tr hEdge).2
  have hView : OuterBufView ctx N₀ φ live stRaw c baseBuf := fun idOpt hBk hLt => by
    obtain ⟨idRaw, rootBufRaw, _, _, hRootInfo, _, _⟩ := hPar.hOuterView idOpt hBk hLt
    have hInP : ctx.al.forest.findRoot p ∈ ctx.spec.inputs := by
      have hv := ctx.ha.resolved_valid
      cases hRootInfo with
      | internal rb _ _ hfb hInt _ _ _ _ =>
        have hMutP : IsMutableRoot ctx p := ⟨by
          have hm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; rw [← hm.2]; exact hInt.notInput,
          fun rb' hrb' => by rw [hfb, Option.some.injEq] at hrb'; subst rb'; exact hInt.notConst⟩
        exact absurd ((isMutableRoot_edge_iff hEdge).mpr hMutP) hNotMut
      | extOut j hO _ _ _ =>
        have hMutP : IsMutableRoot ctx p := by
          have hOutM := List.mem_of_getElem? hO
          refine ⟨fun hIn => (List.nodup_append.mp hv.ext_nodup).2.2 _ (List.mem_append_right _ hIn) _ hOutM rfl,
            fun rb' hrb' => by obtain ⟨b0, hfb0, hnc0, _⟩ := hv.outputs_valid _ hOutM; rw [hfb0, Option.some.injEq] at hrb'; subst rb'; exact hnc0⟩
        exact absurd ((isMutableRoot_edge_iff hEdge).mpr hMutP) hNotMut
      | extIn _ hI _ _ _ => exact List.mem_of_getElem? hI
    have hBaseRk : baseBuf.rank = pa.expr.dims.length := hPar.hExtInRank hInP pa hPaF
    refine outerBufView_step hEdgeRel hPar.hOuterView (fun _ h => h) (fun coord hc => ?_) idOpt hBk hLt
    have hId : eF coord = canonCoord pa.expr.dims.length coord := by
      dsimp only [eF]; rw [hOffLen]; exact evalEdgeMap_id_eq ⟨true, hEk⟩ coord
    have hEqD : ∀ d < baseBuf.rank, (canonCoord pa.expr.dims.length coord).getD d 0 = coord.getD d 0 :=
      fun d hd => canonCoord_getD (hBaseRk ▸ hd) coord
    exact ⟨hId ▸ (ContainsCoord_congr baseBuf hEqD).mpr hc,
      by rw [hId]; exact toAllocCoord_congr hPar.hCM fun d hd => (hEqD d hd).symm⟩
  exact
    { hOuterView := hView, hCM := hPar.hCM
      hExtInRank := fun hIn bn hbn => by
        rw [hChF, Option.some.injEq] at hbn; subst bn
        exact (hPar.hExtInRank (hRootEq ▸ hIn) pa hPaF).trans hEkV.rank_eq.symm
      hMutMeta := fun h => absurd h hNotMut, hFold := fun h => absurd h hNotMut
      hDiag := fun h => absurd h hNotMut, hPhysCov := fun h => absurd h hNotMut }

/-- Stage-3b constructor 2: `.cropOnly false` (`viewBuf = baseBuf.cropBuffer eChild`). -/
theorem outerBackingProps_cropOnly_crop {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {envRaw : Env}
    {c p : Var} {tr : AliasTransform} {baseBuf : BufferVal}
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hrCur : rCur < ctx.spec.loops.size)
    (hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns rCur envRaw)
    (hAg0 : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → envRaw w = ctx.sanEnv w)
    (hStEq : ctx.ap.resolved.storeAt c = rCur)
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .cropOnly false)
    (hPar : OuterBackingProps ctx N₀ φ live stRaw envRaw p baseBuf)
    (hChildB : ctx.fp.rawBoundsAt rCur c = some childBox)
    (hEvChild : evalPureBox ctx.opEnv.exprFns envRaw childBox = .ok eChild) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw c (baseBuf.cropBuffer eChild) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  have hChB := findNode?_basic ctx.hf hChF
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  -- `.cropOnly false` ALWAYS has mutable root (`extRootProps` rejects `.cropOnly false`)!
  have hMut : IsMutableRoot ctx c := by
    have hPaB := findNode?_basic ctx.hf hPaF
    obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx (v := p)
      (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩]; rfl)
    have hNotExt : rn.isInput = false ∧ rn.isConstant = false := by
      constructor
      · cases h0 : rn.isInput with
        | false => rfl
        | true => have := (ep.extRootProps rn hRnF (.inl h0)).emitKind_valid; simp [hEk] at this
      · cases h0 : rn.isConstant with
        | false => rfl
        | true => have := (ep.extRootProps rn hRnF (.inr h0)).emitKind_valid; simp [hEk] at this
    rw [isMutableRoot_edge_iff hEdge]
    refine ⟨fun hIn => by have := hRnI.symm.trans hNotExt.1; simp [hrbSym ▸ hIn] at this, fun rb' hfrb' => ?_⟩
    rw [hfrb, Option.some.injEq] at hfrb'; subst rb'
    have := hRnC.symm.trans hNotExt.2; cases h1 : rb.constant <;> simp [h1] at this ⊢
  have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
  obtain ⟨hBaseNb, hBaseRkFn⟩ := hPar.hMutMeta hMutP
  have hBaseRk : baseBuf.rank = pa.expr.dims.length := hBaseRkFn pa hPaF
  obtain ⟨cb', _, hCB', _, hCBLen, _, _, _, _⟩ := ctx.hf.bounds_complete rCur hrCur ch.expr hChB.expr_mem
  rw [hChB.expr_sym_eq, hChildB, Option.some.injEq] at hCB'; subst cb'
  have hEChildLen : eChild.length = ch.expr.dims.length := (evalPureBox_eq_ok_iff.mp hEvChild).1.trans hCBLen
  obtain ⟨hCropCont, hCropBk, hCropNb, hCropRk⟩ := cropBuffer_edge_dims_props hBaseNb hBaseRk (hEChildLen.trans hEkV.rank_eq)
  have hOffM := aliasEdge_offsets_allZero_sanEnv (ctx := ctx) hEkV.offsets_zero
  have hSlM := aliasEdge_slice_allNone_sanEnv hEdge ep (fun _ h => by rw [hEk] at h; cases h)
  have hOffLen : tr.offsets.length = pa.expr.dims.length := ep.offsets_len.trans hEkV.rank_eq
  let eF : Coord → Coord := evalEdgeMap tr pa.expr.dims.length
    (List.replicate tr.offsets.length 0) (List.replicate tr.outputSlice.length none)
  have hEdgeRel : EdgeMapRel ctx c p tr eF :=
    ⟨(parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge, pa, _, _, hPaF, hOffM, hSlM, fun _ => rfl⟩
  have hBkSub : ∀ id, (baseBuf.cropBuffer eChild).backing = .alloc id → baseBuf.backing = .alloc id := fun id hBk =>
    (cropBuffer_backing_cases baseBuf eChild).elim (fun h => h.symm.trans hBk) (fun h => by rw [h] at hBk; cases hBk)
  have hView : OuterBufView ctx N₀ φ live stRaw c (baseBuf.cropBuffer eChild) :=
    outerBufView_step hEdgeRel hPar.hOuterView hBkSub fun coord hc => by
      have hId : eF coord = canonCoord pa.expr.dims.length coord := by
        dsimp only [eF]; rw [hOffLen]; exact evalEdgeMap_id_eq ⟨false, hEk⟩ coord
      have hcBase : baseBuf.ContainsCoord coord := ((hCropCont coord).mp hc).1
      have hEqD : ∀ d < baseBuf.rank, (canonCoord pa.expr.dims.length coord).getD d 0 = coord.getD d 0 :=
        fun d hd => canonCoord_getD (hBaseRk ▸ hd) coord
      refine ⟨hId ▸ (ContainsCoord_congr baseBuf hEqD).mpr hcBase, ?_⟩
      simp only [BufferVal.toAllocCoord, cropBuffer_coordMap, hId]
      exact toAllocCoord_congr hPar.hCM (fun d hd => (hEqD d hd).symm)
  obtain ⟨_, hEffC, hEffP⟩ := root_unfolded_of_not_shifted hEdge (fun _ _ h => by rw [hEk] at h; cases h) hMut
  have hPhysNone := edge_child_physBounds_none hEdge
  refine
    { hOuterView := hView
      hCM := coordMapInRange_cropBuffer hPar.hCM eChild
      hExtInRank := fun hIn => absurd hIn hMut.1
      hMutMeta := fun _ => ⟨hCropNb, fun bn hbn => by
        rw [hChF, Option.some.injEq] at hbn; subst bn; exact hCropRk.trans hEkV.rank_eq.symm⟩
      hFold := fun _ hNO idOpt hBk hLt d dv hdv => by
        have hFoldP := hPar.hFold hMutP ((ctx.hal.acyclic c p tr hEdge).2 ▸ hNO) idOpt (hBkSub idOpt hBk) hLt
        have hFF := (cropBuffer_dim_props baseBuf eChild d).2.1
        have hdB : d < baseBuf.dims.length := by
          have := (List.getElem?_eq_some_iff.mp hdv).1; have := cropBuffer_rank baseBuf eChild
          unfold BufferVal.rank at this; omega
        have hdvP := List.getElem?_eq_getElem hdB
        simp only [hdv, hdvP, Option.map_some, Option.some.injEq] at hFF
        rw [hFF, hFoldP d _ hdvP, hEffC d, hEffP d]
      hDiag := fun _ hNO hD idOpt hBk hLt => by
        have hDP : ctx.al.forest.chainIsDiagonal p = true := by
          have hParE := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge
          have hLen := List.length_pos_of_mem hEdge
          unfold AliasForest.chainIsDiagonal at hD ⊢
          cases hL : ctx.al.forest.parentOf.length with
          | zero => omega
          | succ k =>
            rw [hL] at hD; unfold AliasForest.chainIsDiagonalFuel at hD; rw [hParE] at hD
            dsimp only at hD; rw [hEk] at hD
            exact chainIsDiagonalFuel_mono_conc hD
        obtain ⟨offs, hDiagP, hStrP⟩ := hPar.hDiag hMutP ((ctx.hal.acyclic c p tr hEdge).2 ▸ hNO) hDP idOpt (hBkSub idOpt hBk) hLt
        refine ⟨offs, fun hNE => ?_, fun d dv hdv => ?_⟩
        · obtain ⟨c0, hc0⟩ := exists_containsCoord_of_ne hCropNb hNE
          have hBaseNE : baseBuf.isEmpty = false := by
            cases h0 : baseBuf.isEmpty with
            | false => rfl
            | true => exact absurd ((hCropCont c0).mp hc0).1 ((isEmpty_iff_no_coord hBaseNb).mp h0 c0)
          exact diagonalCoordMap_cropBuffer (hDiagP hBaseNE) eChild
        · have hS := (cropBuffer_dim_props baseBuf eChild d).1
          have hdB : d < baseBuf.dims.length := by
            have := (List.getElem?_eq_some_iff.mp hdv).1; have := cropBuffer_rank baseBuf eChild
            unfold BufferVal.rank at this; omega
          have hdvP := List.getElem?_eq_getElem hdB
          simp only [hdv, hdvP, Option.map_some, Option.some.injEq] at hS
          rw [hS]; exact hStrP d _ hdvP
      hPhysCov := fun _ idOpt hBk hLt => by
        refine ⟨childBox, eChild, by rw [hPhysNone, hStEq]; exact hChildB, hEvChild, fun coord hCoord => ?_⟩
        have hInBase := aliasChild_cMap_in_outerBase hrCur hAncLV hAg0 hStEq hEdge hPaF hPar hMut (hBkSub idOpt hBk) hLt hOffM hSlM hChildB hEvChild coord hCoord
        have hId : evalEdgeMap tr pa.expr.dims.length (List.replicate tr.offsets.length 0) (List.replicate tr.outputSlice.length none) coord =
            canonCoord pa.expr.dims.length coord := by rw [hOffLen]; exact evalEdgeMap_id_eq ⟨false, hEk⟩ coord
        rw [hId] at hInBase
        have hBaseC := (ContainsCoord_congr baseBuf fun d hd => canonCoord_getD (hBaseRk ▸ hd) coord).mp hInBase
        exact (hCropCont coord).mpr ⟨hBaseC, hCoord⟩ }

/-- Stage-3b constructor 3: `.sliceView slices` (`viewBuf = (baseBuf.sliceBuffer sliceVals).cropBuffer eChild`). -/
theorem outerBackingProps_sliceView {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {envRaw : Env}
    {c p : Var} {tr : AliasTransform} {slices : List (Option Expr)} {baseBuf : BufferVal}
    {sliceVals : List (Option Int)} {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hrCur : rCur < ctx.spec.loops.size)
    (hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns rCur envRaw)
    (hAg0 : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → envRaw w = ctx.sanEnv w)
    (hStEq : ctx.ap.resolved.storeAt c = rCur)
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .sliceView slices)
    (hPar : OuterBackingProps ctx N₀ φ live stRaw envRaw p baseBuf)
    (hSlEv : (slices.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns envRaw e).map some) = .ok sliceVals)
    (hChildB : ctx.fp.rawBoundsAt rCur c = some childBox)
    (hEvChild : evalPureBox ctx.opEnv.exprFns envRaw childBox = .ok eChild) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw c ((baseBuf.sliceBuffer sliceVals).cropBuffer eChild) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  have hChB := findNode?_basic ctx.hf hChF
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  have hMut : IsMutableRoot ctx c := by
    have hPaB := findNode?_basic ctx.hf hPaF
    obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx (v := p)
      (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩]; rfl)
    have hNotExt : rn.isInput = false ∧ rn.isConstant = false := by
      constructor
      · cases h0 : rn.isInput with | false => rfl | true => have := (ep.extRootProps rn hRnF (.inl h0)).emitKind_valid; simp [hEk] at this
      · cases h0 : rn.isConstant with | false => rfl | true => have := (ep.extRootProps rn hRnF (.inr h0)).emitKind_valid; simp [hEk] at this
    rw [isMutableRoot_edge_iff hEdge]
    refine ⟨fun hIn => by have := hRnI.symm.trans hNotExt.1; simp [hrbSym ▸ hIn] at this, fun rb' hfrb' => ?_⟩
    rw [hfrb, Option.some.injEq] at hfrb'; subst rb'
    have := hRnC.symm.trans hNotExt.2; cases h1 : rb.constant <;> simp [h1] at this ⊢
  have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
  obtain ⟨hBaseNb, hBaseRkFn⟩ := hPar.hMutMeta hMutP
  have hBaseRk : baseBuf.rank = pa.expr.dims.length := hBaseRkFn pa hPaF
  have hSlEq : tr.outputSlice = slices := (ep.bwd_outputSlice_eq hEkV.isBackward).trans hEkV.slices_eq.symm
  have hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals := by
    rw [← hSlEv, hSlEq]
    refine list_mapM_congr_exc fun s? hs => ?_
    cases s? with
    | none => rfl
    | some e => dsimp only; rw [evalPureInt_agreeOn_scope (ep.outputSlice_safe _ (hSlEq.symm ▸ hs) e rfl) hAg0]
  have hOffM := aliasEdge_offsets_allZero_sanEnv (ctx := ctx) hEkV.offsets_zero
  obtain ⟨hSlLen, hSlShape⟩ := mapM_optExpr_isSome_match (hSlEq ▸ hSlM)
  have hCountEq : sliceVals.countP Option.isSome = slices.countP Option.isSome := by
    simp only [List.countP_eq_length_filter]; exact (filter_isSome_length_eq slices sliceVals hSlLen hSlShape).symm
  have hSlLeRk : sliceVals.length ≤ baseBuf.rank := by rw [hBaseRk, ← hSlLen]; exact hEkV.slices_len_le
  set tmpBuf := baseBuf.sliceBuffer sliceVals
  obtain ⟨hTmpCM, hTmpNbFn, hTmpBkEq, hTmpMap, hTmpCont⟩ := sliceBuffer_props hSlLeRk hPar.hCM
  have hTmpNb := hTmpNbFn hBaseNb
  have hTmpRk : tmpBuf.rank = ch.expr.dims.length := by
    have h1 : tmpBuf.rank + slices.countP Option.isSome = pa.expr.dims.length := by
      have := sliceBuffer_rank_eq hSlLeRk; rwa [hBaseRk, hCountEq] at this
    have h2 := hEkV.rank_add; omega
  obtain ⟨cb', _, hCB', _, hCBLen, _, _, _, _⟩ := ctx.hf.bounds_complete rCur hrCur ch.expr hChB.expr_mem
  rw [hChB.expr_sym_eq, hChildB, Option.some.injEq] at hCB'; subst cb'
  have hEChildLen : eChild.length = ch.expr.dims.length := (evalPureBox_eq_ok_iff.mp hEvChild).1.trans hCBLen
  obtain ⟨hCropCont, hCropBk, hCropNb, hCropRk⟩ := cropBuffer_edge_dims_props hTmpNb hTmpRk hEChildLen
  let eF : Coord → Coord := evalEdgeMap tr pa.expr.dims.length (List.replicate tr.offsets.length 0) sliceVals
  have hEdgeRel : EdgeMapRel ctx c p tr eF :=
    ⟨(parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge, pa, _, _, hPaF, hOffM, hSlM, fun _ => rfl⟩
  have hTmpBkSub : ∀ id, tmpBuf.backing = .alloc id → baseBuf.backing = .alloc id ∧
      ((sliceVals.zipIdx).all (fun (v?, d) => match v? with | some v => (baseBuf.dim d).contains v | none => true)) = true := fun id hBk => by
    rw [hTmpBkEq] at hBk; split at hBk
    · rename_i hCond; exact ⟨hBk, hCond⟩
    · cases hBk
  have hBkSub : ∀ id, (tmpBuf.cropBuffer eChild).backing = .alloc id → baseBuf.backing = .alloc id := fun id hBk =>
    (hTmpBkSub id ((cropBuffer_backing_cases tmpBuf eChild).elim (fun h => h.symm.trans hBk) (fun h => by rw [h] at hBk; cases hBk))).1
  have hView : OuterBufView ctx N₀ φ live stRaw c (tmpBuf.cropBuffer eChild) := by
    intro idOpt hBk hLt
    have hTmpBk : tmpBuf.backing = .alloc idOpt :=
      (cropBuffer_backing_cases tmpBuf eChild).elim (fun h => h.symm.trans hBk) (fun h => by rw [h] at hBk; cases hBk)
    obtain ⟨hBaseBk, hAllIn⟩ := hTmpBkSub idOpt hTmpBk
    have hSlIn : ∀ d v, sliceVals[d]? = some (some v) → (baseBuf.dim d).Contains v := fun d v hdv => by
      have hdLt := (List.getElem?_eq_some_iff.mp hdv).1
      have hMem : (some v, d) ∈ sliceVals.zipIdx := List.mem_iff_getElem.mpr
        ⟨d, by simp [hdLt], by simp [List.getElem_zipIdx, Option.some.inj ((List.getElem?_eq_getElem hdLt).symm.trans hdv)]⟩
      have h1 := List.all_eq_true.mp hAllIn (some v, d) hMem
      exact (DimVal.contains_iff _ _).mp h1
    refine outerBufView_step hEdgeRel hPar.hOuterView hBkSub (fun coord hc => ?_) idOpt hBk hLt
    have hcTmp : tmpBuf.ContainsCoord coord := ((hCropCont coord).mp hc).1
    have hEqD : ∀ d < baseBuf.rank, (eF coord).getD d 0 = (insertSlicedCoords sliceVals coord).getD d 0 :=
      fun d hd => evalEdgeMap_sliceView_getD_eq_insertSlicedCoords hEk pa.expr.dims.length _ sliceVals coord d (hBaseRk ▸ hd)
    refine ⟨(ContainsCoord_congr baseBuf hEqD).mpr ((hTmpCont coord).mp ⟨hcTmp, hSlIn⟩), ?_⟩
    simp only [BufferVal.toAllocCoord, cropBuffer_coordMap]
    exact (hTmpMap coord).trans (toAllocCoord_congr hPar.hCM fun d hd => (hEqD d hd).symm)
  obtain ⟨_, hEffC, hEffP⟩ := root_unfolded_of_not_shifted hEdge (fun _ _ h => by rw [hEk] at h; cases h) hMut
  have hPhysNone := edge_child_physBounds_none hEdge
  refine
    { hOuterView := hView
      hCM := coordMapInRange_cropBuffer hTmpCM eChild
      hExtInRank := fun hIn => absurd hIn hMut.1
      hMutMeta := fun _ => ⟨hCropNb, fun bn hbn => by rw [hChF, Option.some.injEq] at hbn; subst bn; exact hCropRk⟩
      hFold := fun _ hNO idOpt hBk hLt d dv hdv => by
        have hFoldP := hPar.hFold hMutP ((ctx.hal.acyclic c p tr hEdge).2 ▸ hNO) idOpt (hBkSub idOpt hBk) hLt
        have hFF := (cropBuffer_dim_props tmpBuf eChild d).2.1
        have hdT : d < tmpBuf.dims.length := by
          have := (List.getElem?_eq_some_iff.mp hdv).1; have := cropBuffer_rank tmpBuf eChild
          unfold BufferVal.rank at this; omega
        have hdvT := List.getElem?_eq_getElem hdT
        simp only [hdv, hdvT, Option.map_some, Option.some.injEq] at hFF
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (sliceBuffer_dims_mem (List.mem_of_getElem? hdvT))
        rw [hFF, hFoldP k _ (by rw [List.getElem?_eq_getElem hk, hgk]), hEffC d, hEffP k]
      hDiag := fun _ _ hD => absurd hD (by rw [aliasEdge_not_diag_of_sliceOrTranspose hEdge (.inl ⟨slices, hEk⟩)]; decide)
      hPhysCov := fun _ idOpt hBk hLt => by
        refine ⟨childBox, eChild, by rw [hPhysNone, hStEq]; exact hChildB, hEvChild, fun coord hCoord => ?_⟩
        have hInBase := aliasChild_cMap_in_outerBase hrCur hAncLV hAg0 hStEq hEdge hPaF hPar hMut (hBkSub idOpt hBk) hLt hOffM hSlM hChildB hEvChild coord hCoord
        have hEqD : ∀ d < baseBuf.rank, (eF coord).getD d 0 = (insertSlicedCoords sliceVals coord).getD d 0 :=
          fun d hd => evalEdgeMap_sliceView_getD_eq_insertSlicedCoords hEk pa.expr.dims.length _ sliceVals coord d (hBaseRk ▸ hd)
        have hInIns : baseBuf.ContainsCoord (insertSlicedCoords sliceVals coord) :=
          (ContainsCoord_congr baseBuf hEqD).mp hInBase
        exact (hCropCont coord).mpr ⟨((hTmpCont coord).mpr hInIns).1, hCoord⟩ }

/-- Stage-3b constructor 4: `.transposeView perm noCrop`
    (`viewBuf = if noCrop then baseBuf.transpose perm else (baseBuf.transpose perm).cropBuffer eChild`). -/
theorem outerBackingProps_transposeView {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {envRaw : Env}
    {c p : Var} {tr : AliasTransform} {perm : List (Option Nat)} {noCrop : Bool}
    {baseBuf viewBuf : BufferVal}
    (hrCur : rCur < ctx.spec.loops.size)
    (hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns rCur envRaw)
    (hAg0 : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → envRaw w = ctx.sanEnv w)
    (hStEq : ctx.ap.resolved.storeAt c = rCur)
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .transposeView perm noCrop)
    (hPar : OuterBackingProps ctx N₀ φ live stRaw envRaw p baseBuf)
    (hViewSpec :
      (noCrop = true ∧ viewBuf = baseBuf.transpose perm) ∨
      (noCrop = false ∧ ∃ childBox eChild,
        ctx.fp.rawBoundsAt rCur c = some childBox ∧
        evalPureBox ctx.opEnv.exprFns envRaw childBox = .ok eChild ∧
        viewBuf = (baseBuf.transpose perm).cropBuffer eChild)) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw c viewBuf := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  have hChB := findNode?_basic ctx.hf hChF
  have hPaB := findNode?_basic ctx.hf hPaF
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  rcases hViewSpec with ⟨rfl, rfl⟩ | ⟨rfl, childBox, eChild, hChildB, hEvChild, rfl⟩
  · -- `noCrop = true`: `AliasEdgeExtRootProps` guarantees the root is a constant buffer (never `< N₀` alloc!).
    have hNotMut := notMut_of_noCrop_true hEdge (by simp [hEk])
    obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx (v := p)
      (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩]; rfl)
    have hExt : rn.isInput = true ∨ rn.isConstant = true := by
      by_contra hNeither; push Not at hNeither
      have hNI : rn.isInput = false := by cases h0 : rn.isInput <;> simp_all
      have hNC : rn.isConstant = false := by cases h0 : rn.isConstant <;> simp_all
      have := (ep.mutRootProps rn hRnF hNI hNC).noCrop_false; simp [hEk] at this
    have hExtV := (ep.extRootProps rn hRnF hExt).emitKind_valid
    simp only [hEk] at hExtV
    obtain ⟨_, cb, hcb, _⟩ := hExtV
    have hRnB := findNode?_basic ctx.hf hRnF
    have hRnEq : rn.expr = rb := Option.some.inj
      (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hRnB.expr_mem, hRnB.expr_sym_eq⟩).symm.trans hfrb)
    rw [hRnEq] at hcb
    have hView : OuterBufView ctx N₀ φ live stRaw c (baseBuf.transpose perm) := fun idOpt hBk hLt => by
      have hBaseBk : baseBuf.backing = .alloc idOpt := hBk
      obtain ⟨idRaw, rootBufRaw, _, _, hRootInfo, _, _⟩ := hPar.hOuterView idOpt hBaseBk hLt
      cases hRootInfo with
      | internal rb' _ _ hfb' hInt' _ _ _ _ =>
        have hEq := Option.some.inj (hfb'.symm.trans hfrb); subst rb'
        have := hInt'.notConst; rw [hcb] at this; simp at this
      | extOut j hO _ _ _ =>
        obtain ⟨rb', hfb', hnc', _⟩ := hv.outputs_valid _ (List.mem_of_getElem? hO)
        have hEq := Option.some.inj (hfb'.symm.trans hfrb); subst rb'; rw [hcb] at hnc'; cases hnc'
      | extIn i hI _ _ _ =>
        obtain ⟨rb', hfb', hnc', _⟩ := hv.inputs_valid _ (List.mem_of_getElem? hI)
        have hEq := Option.some.inj (hfb'.symm.trans hfrb); subst rb'; rw [hcb] at hnc'; cases hnc'
    exact
      { hOuterView := hView, hCM := coordMapInRange_transpose_any baseBuf perm
        hExtInRank := fun hIn => by
          have hPIn : ctx.al.forest.findRoot p ∈ ctx.spec.inputs := (ctx.hal.acyclic c p tr hEdge).2 ▸ hIn
          have hIsIn : rn.isInput = true := hRnI.trans (decide_eq_true_eq.mpr (hrbSym.symm ▸ hPIn))
          have hF := (ep.extRootProps rn hRnF (.inl hIsIn)).emitKind_valid
          simp only [hEk] at hF; rw [hIsIn] at hF; exact absurd hF.1 (by decide)
        hMutMeta := fun h => absurd h hNotMut, hFold := fun h => absurd h hNotMut
        hDiag := fun h => absurd h hNotMut, hPhysCov := fun h => absurd h hNotMut }
  · -- `noCrop = false`: mutable root!
    have hMut : IsMutableRoot ctx c := by
      obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx (v := p)
        (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩]; rfl)
      have hNotExt : rn.isInput = false ∧ rn.isConstant = false := by
        constructor
        · cases h0 : rn.isInput with | false => rfl | true => have := (ep.extRootProps rn hRnF (.inl h0)).emitKind_valid; simp [hEk] at this
        · cases h0 : rn.isConstant with | false => rfl | true => have := (ep.extRootProps rn hRnF (.inr h0)).emitKind_valid; simp [hEk] at this
      rw [isMutableRoot_edge_iff hEdge]
      refine ⟨fun hIn => by have := hRnI.symm.trans hNotExt.1; simp [hrbSym ▸ hIn] at this, fun rb' hfrb' => ?_⟩
      rw [hfrb, Option.some.injEq] at hfrb'; subst rb'
      have := hRnC.symm.trans hNotExt.2; cases h1 : rb.constant <;> simp [h1] at this ⊢
    have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
    obtain ⟨hBaseNb, hBaseRkFn⟩ := hPar.hMutMeta hMutP
    have hBaseRk : baseBuf.rank = pa.expr.dims.length := hBaseRkFn pa hPaF
    have hBijP : isBijectivePerm pa.expr.dims.length perm = true := hEkV.rank_eq ▸ hEkV.bijective
    set tmpBuf := baseBuf.transpose perm
    obtain ⟨hTmpBk, _, hTmpRk, hTmpNb, _⟩ := transpose_nonBroadcast_props hBaseNb hBaseRk hBijP
    have hTmpCM := coordMapInRange_transpose hBaseNb hBaseRk hBijP
    have hTmpCont := transpose_containsCoord_iff (le_of_eq hBaseRk) hBijP
    have hTmpMap := transpose_toAllocCoord_of_nonBroadcast hBaseNb hBaseRk hPar.hCM hBijP
    obtain ⟨cb', _, hCB', _, hCBLen, _, _, _, _⟩ := ctx.hf.bounds_complete rCur hrCur ch.expr hChB.expr_mem
    rw [hChB.expr_sym_eq, hChildB, Option.some.injEq] at hCB'; subst cb'
    have hEChildLen : eChild.length = ch.expr.dims.length := (evalPureBox_eq_ok_iff.mp hEvChild).1.trans hCBLen
    obtain ⟨hCropCont, _, hCropNb, hCropRk⟩ := cropBuffer_edge_dims_props hTmpNb hTmpRk (hEChildLen.trans hEkV.rank_eq)
    have hOffM := aliasEdge_offsets_allZero_sanEnv (ctx := ctx) hEkV.offsets_zero
    have hSlM := aliasEdge_slice_allNone_sanEnv hEdge ep (fun _ h => by rw [hEk] at h; cases h)
    let eF : Coord → Coord := evalEdgeMap tr pa.expr.dims.length
      (List.replicate tr.offsets.length 0) (List.replicate tr.outputSlice.length none)
    have hEdgeRel : EdgeMapRel ctx c p tr eF :=
      ⟨(parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge, pa, _, _, hPaF, hOffM, hSlM, fun _ => rfl⟩
    have hCMapEq : ∀ coord, eF coord = transposeInvCoord pa.expr.dims.length perm coord := fun coord => by
      simp only [eF, evalEdgeMap, hEk, transposeInvCoord]; rfl
    have hBkSub : ∀ id, (tmpBuf.cropBuffer eChild).backing = .alloc id → baseBuf.backing = .alloc id := fun id hBk =>
      hTmpBk.symm.trans ((cropBuffer_backing_cases tmpBuf eChild).elim (fun h => h.symm.trans hBk) (fun h => by rw [h] at hBk; cases hBk))
    have hView : OuterBufView ctx N₀ φ live stRaw c (tmpBuf.cropBuffer eChild) :=
      outerBufView_step hEdgeRel hPar.hOuterView hBkSub fun coord hc => by
        rw [hCMapEq coord]
        refine ⟨(hTmpCont coord).mp ((hCropCont coord).mp hc).1, ?_⟩
        simp only [BufferVal.toAllocCoord, cropBuffer_coordMap]; exact hTmpMap coord
    obtain ⟨_, hEffC, hEffP⟩ := root_unfolded_of_not_shifted hEdge (fun _ _ h => by rw [hEk] at h; cases h) hMut
    have hPhysNone := edge_child_physBounds_none hEdge
    refine
      { hOuterView := hView
        hCM := coordMapInRange_cropBuffer hTmpCM eChild
        hExtInRank := fun hIn => absurd hIn hMut.1
        hMutMeta := fun _ => ⟨hCropNb, fun bn hbn => by rw [hChF, Option.some.injEq] at hbn; subst bn; exact hCropRk.trans hEkV.rank_eq.symm⟩
        hFold := fun _ hNO idOpt hBk hLt d dv hdv => by
          have hFoldP := hPar.hFold hMutP ((ctx.hal.acyclic c p tr hEdge).2 ▸ hNO) idOpt (hBkSub idOpt hBk) hLt
          have hFF := (cropBuffer_dim_props tmpBuf eChild d).2.1
          have hdT : d < tmpBuf.dims.length := by
            have := (List.getElem?_eq_some_iff.mp hdv).1; have := cropBuffer_rank tmpBuf eChild
            unfold BufferVal.rank at this; omega
          have hdvT := List.getElem?_eq_getElem hdT
          simp only [hdv, hdvT, Option.map_some, Option.some.injEq] at hFF
          obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (transpose_dims_mem hBaseNb hBaseRk hBijP (List.mem_of_getElem? hdvT))
          rw [hFF, hFoldP k _ (by rw [List.getElem?_eq_getElem hk, hgk]), hEffC d, hEffP k]
        hDiag := fun _ _ hD => absurd hD (by rw [aliasEdge_not_diag_of_sliceOrTranspose hEdge (.inr ⟨perm, false, hEk⟩)]; decide)
        hPhysCov := fun _ idOpt hBk hLt => by
          refine ⟨childBox, eChild, by rw [hPhysNone, hStEq]; exact hChildB, hEvChild, fun coord hCoord => ?_⟩
          have hInBase := aliasChild_cMap_in_outerBase hrCur hAncLV hAg0 hStEq hEdge hPaF hPar hMut (hBkSub idOpt hBk) hLt hOffM hSlM hChildB hEvChild coord hCoord
          change baseBuf.ContainsCoord (eF coord) at hInBase
          rw [hCMapEq coord] at hInBase
          exact (hCropCont coord).mpr ⟨(hTmpCont coord).mpr hInBase, hCoord⟩ }

/-- Stage-3b constructor 5: `.shiftedMakeBuffer offs inh`
    (`buildMakeBufferVal (some (.ptr (baseBuf.bufferAt atVals))) elemSize rawDims = .ok viewBuf`). -/
theorem outerBackingProps_shiftedMakeBuffer {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {envRaw : Env}
    {c p : Var} {tr : AliasTransform} {offs : List Expr} {inh : List Bool}
    {baseBuf viewBuf : BufferVal} {offVals : List Int}
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    {elemSize : Int} {rawDims : List DimVal} {atVals : List (Option Int)}
    (hrCur : rCur < ctx.spec.loops.size)
    (hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns rCur envRaw)
    (hAg0 : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → envRaw w = ctx.sanEnv w)
    (hStEq : ctx.ap.resolved.storeAt c = rCur)
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .shiftedMakeBuffer offs inh)
    (hPar : OuterBackingProps ctx N₀ φ live stRaw envRaw p baseBuf)
    (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hChildB : ctx.fp.rawBoundsAt rCur c = some childBox)
    (hEvChild : evalPureBox ctx.opEnv.exprFns envRaw childBox = .ok eChild)
    (hElNN : elemSize ≥ 0)
    (hRawAllD : ∀ (d : Nat) (dv : DimVal), rawDims[d]? = some dv →
      dv.stride = 1 ∧ dv.allocExtent ≥ 0 ∧
      dv.foldFactor = ((if inh.getD d false then ctx.al.effectiveDimFoldAt c d else none).map (·.factor)).getD DimVal.unfolded ∧
      (inh.getD d false = true → atVals[d]? = some none) ∧
      (inh.getD d false = false → atVals[d]? = some (some (dv.min + offVals.getD d 0))))
    (hContRaw : ∀ coord : Coord,
      (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (coord.getD i 0)) ↔ MathBuf.CoordInOptBox eChild coord)
    (hBuild : buildMakeBufferVal (some (.ptr (baseBuf.bufferAt atVals))) elemSize rawDims = .ok viewBuf)
    (hLens : ∀ bn : BufferNode, ctx.ap.findNode? c = some bn →
      rawDims.length = bn.expr.dims.length ∧ atVals.length = bn.expr.dims.length) :
    OuterBackingProps ctx N₀ φ live stRaw envRaw c viewBuf := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  obtain ⟨hRawLen, hAtLen⟩ := hLens ch hChF
  obtain ⟨rn, hRnF, hRnNI, hRnNO, hRnNC⟩ := hEkV.root_internal
  have hRnB := findNode?_basic ctx.hf hRnF
  have hRootEq := (ctx.hal.acyclic c p tr hEdge).2
  have hMutP : IsMutableRoot ctx p :=
    ⟨fun hIn => (by have := hRnB.isInput_eq; rw [hRnNI, decide_eq_true_eq.mpr (hRnB.expr_sym_eq.symm ▸ hIn)] at this; cases this),
     fun rb hfrb => (by
       have hEq : rb = rn.expr := Option.some.inj (hfrb.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hRnB.expr_mem, hRnB.expr_sym_eq⟩))
       subst rb; have := hRnB.isConstant_eq; rw [hRnNC] at this; cases h1 : rn.expr.constant <;> simp [h1] at this ⊢)⟩
  have hMut : IsMutableRoot ctx c := (isMutableRoot_edge_iff hEdge).mpr hMutP
  have hRootNO_P : ctx.al.forest.findRoot p ∉ ctx.spec.outputs := fun hOut => by
    have := hRnB.isOutput_eq; rw [hRnNO, decide_eq_true_eq.mpr (hRnB.expr_sym_eq.symm ▸ hOut)] at this; cases this
  obtain ⟨hBaseNb, hBaseRkFn⟩ := hPar.hMutMeta hMutP
  have hBaseRk : baseBuf.rank = pa.expr.dims.length := hBaseRkFn pa hPaF
  have hSlM := aliasEdge_slice_allNone_sanEnv hEdge ep (fun _ h => by rw [hEk] at h; cases h)
  have hOffValLen : offVals.length = pa.expr.dims.length := by
    rw [(mapM_except_eq_ok_iff.mp hOffM).1.symm, ep.offsets_len, hEkV.rank_eq]
  obtain ⟨child0, hB0, _, _, hDims0, hNb0, hCM0, hBk0⟩ := shiftedMakeBuffer_any_props hElNN
    (fun d hd => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hd; have := (hRawAllD k d (by rw [List.getElem?_eq_getElem hk, hgk])).1; omega)
    (fun d hd => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hd; exact (hRawAllD k d (by rw [List.getElem?_eq_getElem hk, hgk])).2.1)
  rw [hBuild, Except.ok.injEq] at hB0; subst child0
  have hBkSub : ∀ id, viewBuf.backing = .alloc id → baseBuf.backing = .alloc id := fun id hBk =>
    hBk0.elim (fun h => h.symm.trans hBk) (fun h => by rw [h] at hBk; cases hBk)
  have hViewContIff : ∀ coord, viewBuf.ContainsCoord coord ↔ MathBuf.CoordInOptBox eChild coord :=
    fun coord => by unfold BufferVal.ContainsCoord; rw [hDims0]; exact hContRaw coord
  let eF : Coord → Coord := evalEdgeMap tr pa.expr.dims.length offVals (List.replicate tr.outputSlice.length none)
  have hEdgeRel : EdgeMapRel ctx c p tr eF :=
    ⟨(parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge, pa, _, _, hPaF, hOffM, hSlM, fun _ => rfl⟩
  -- Key outer-allocation non-empty properties via `shiftedMakeBuffer_nonempty_props`!
  have hOuterNE : ∀ idOpt, viewBuf.backing = .alloc idOpt → idOpt.id < N₀ → viewBuf.isEmpty = false →
      ∃ offs : List Int, DiagonalCoordMap viewBuf offs ∧
        ∀ coord, viewBuf.toAllocCoord coord = baseBuf.toAllocCoord (eF coord) := fun idOpt hBk hLt hNE => by
    have hBaseBk := hBkSub idOpt hBk
    have hInBaseAll := aliasChild_cMap_in_outerBase hrCur hAncLV hAg0 hStEq hEdge hPaF hPar hMut hBaseBk hLt hOffM hSlM hChildB hEvChild
    obtain ⟨c0, hc0⟩ := exists_containsCoord_of_ne hNb0 hNE
    have hBaseNE : baseBuf.isEmpty = false := by
      cases h0 : baseBuf.isEmpty with
      | false => rfl
      | true => exact absurd (hInBaseAll c0 ((hViewContIff c0).mp hc0)) ((isEmpty_iff_no_coord hBaseNb).mp h0 _)
    obtain ⟨pOffs, hpDiag, _⟩ := hPar.hDiag hMutP hRootNO_P hEkV.chain_diag idOpt hBaseBk hLt
    have hFoldP := hPar.hFold hMutP hRootNO_P idOpt hBaseBk hLt
    have hMinInBase := hInBaseAll (rawDims.map (·.min)) ((hViewContIff _).mp fun d dv hdv => by
      rw [hDims0] at hdv; have := (hRawAllD d dv hdv).1
      have hMinLeMax : dv.min ≤ dv.max := by rcases hc0 d dv (hDims0 ▸ hdv) with _ | ⟨_, _⟩ <;> omega
      simp [List.getD_eq_getElem?_getD, List.getElem?_map, hdv]; exact Or.inr ⟨le_refl _, hMinLeMax⟩)
    obtain ⟨child1, hB1, _, _, _, _, _, hDiag1, hMap1⟩ :=
      shiftedMakeBuffer_nonempty_props hBaseRk (by rw [hBaseBk]; rfl) (hpDiag hBaseNE) hElNN
        (hRawLen.trans hEkV.rank_eq) hOffValLen (hAtLen.trans hEkV.rank_eq) fun d hd dv hdv => by
          have hRD := hRawAllD d dv hdv
          have hdB : d < baseBuf.dims.length := by unfold BufferVal.rank at hBaseRk; omega
          have hParDimEq : baseBuf.dim d = baseBuf.dims[d] := by
            simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdB]
          have hParFold := hFoldP d baseBuf.dims[d] (List.getElem?_eq_getElem hdB)
          have hEffStep := effectiveDimFoldAt_step_shifted hEdge hEk hChF (hEkV.rank_eq.symm ▸ hd)
          refine ⟨hRD.1, hRD.2.1, fun hInhT => ?_, fun hInhF => ?_⟩
          · obtain ⟨fi, hEffC, hEffP, _, hFiPos⟩ := hEffStep.2 hInhT
            have hOff0 : offVals.getD d 0 = 0 := by
              have hdO : d < tr.offsets.length := by rw [ep.offsets_len, hEkV.rank_eq]; exact hd
              have hGetO : tr.offsets[d]? = some (offs.getD d (.const 0)) := by
                rw [← hEkV.offs_eq, List.getElem?_eq_getElem (hEkV.offs_eq ▸ hdO),
                    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (hEkV.offs_eq ▸ hdO)]; rfl
              have hMapD := (mapM_except_eq_ok_iff.mp hOffM).2 d (offs.getD d (.const 0)) (offVals[d]'(by omega))
                hGetO (List.getElem?_eq_getElem (by omega))
              rw [isConstZero_evalPureInt (hEkV.inh_zero_off d (hEkV.rank_eq.symm ▸ hd) hInhT), Except.ok.injEq] at hMapD
              simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show d < offVals.length by omega), ← hMapD]
            exact ⟨by rw [hRD.2.2.1, hInhT]; simp [hEffC, hFiPos], by rw [hParDimEq, hParFold, hEffP]; exact hFiPos,
              hOff0, hRD.2.2.2.1 hInhT⟩
          · have hAtD : (eF (rawDims.map (·.min))).getD d 0 = dv.min + offVals.getD d 0 := by
              simp [eF, evalEdgeMap, hEk, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hd, hdv]
            exact ⟨by rw [hRD.2.2.1, hInhF]; simp [DimVal.unfolded],
              by rw [hParDimEq, hParFold, (hEffStep.1 hInhF).2]; simp [DimVal.unfolded],
              hRD.2.2.2.2 hInhF, by rw [hParDimEq, ← hAtD]; exact hMinInBase d baseBuf.dims[d] (List.getElem?_eq_getElem hdB)⟩
    rw [hBuild, Except.ok.injEq] at hB1; subst child1
    exact ⟨List.zipWith (· + ·) pOffs offVals, hDiag1, fun coord => by simpa [eF, evalEdgeMap, hEk] using hMap1 coord⟩
  have hPhysNone := edge_child_physBounds_none hEdge
  refine
    { hOuterView := fun idOpt hBk hLt => by
        have hInBaseAll := aliasChild_cMap_in_outerBase hrCur hAncLV hAg0 hStEq hEdge hPaF hPar hMut (hBkSub idOpt hBk) hLt hOffM hSlM hChildB hEvChild
        refine outerBufView_step hEdgeRel hPar.hOuterView hBkSub (fun coord hc => ?_) idOpt hBk hLt
        have hNE : viewBuf.isEmpty = false := by
          cases h0 : viewBuf.isEmpty with | false => rfl | true => exact absurd hc ((isEmpty_iff_no_coord hNb0).mp h0 coord)
        obtain ⟨_, _, hMap⟩ := hOuterNE idOpt hBk hLt hNE
        exact ⟨hInBaseAll coord ((hViewContIff coord).mp hc), hMap coord⟩
      hCM := hCM0
      hExtInRank := fun hIn => absurd hIn hMut.1
      hMutMeta := fun _ => ⟨hNb0, fun bn hbn => by rw [hChF, Option.some.injEq] at hbn; subst bn; unfold BufferVal.rank; rw [hDims0, hRawLen]⟩
      hFold := fun _ _ _ _ _ d dv hdv => by
        rw [hDims0] at hdv
        have hEffStep := effectiveDimFoldAt_step_shifted hEdge hEk hChF (hRawLen ▸ (List.getElem?_eq_some_iff.mp hdv).1)
        rw [(hRawAllD d dv hdv).2.2.1]
        cases hInh : inh.getD d false with
        | true => simp
        | false => rw [(hEffStep.1 hInh).1]; simp
      hDiag := fun _ _ _ idOpt hBk hLt => by
        by_cases hNE : viewBuf.isEmpty = false
        · obtain ⟨offs', hD', _⟩ := hOuterNE idOpt hBk hLt hNE
          exact ⟨offs', fun _ => hD', fun d dv hdv => (hRawAllD d dv (hDims0 ▸ hdv)).1⟩
        · exact ⟨[], fun h => absurd h hNE, fun d dv hdv => (hRawAllD d dv (hDims0 ▸ hdv)).1⟩
      hPhysCov := fun _ _ _ _ => ⟨childBox, eChild, by rw [hPhysNone, hStEq]; exact hChildB, hEvChild,
        fun coord hc => (hViewContIff coord).mpr hc⟩ }

end Slinky.Builder
