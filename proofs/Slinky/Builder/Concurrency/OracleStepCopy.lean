/-
Per-phase `NoFailStep` preservation helpers for copy edges (`step_lowerCopy` and `step_copyEdge`).
-/

module

public import Slinky.Builder.Concurrency.OracleStepAlias

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Freshness, Declared Buffers, & Pure-List Helpers -/

/-- Copy-edge temporary symbols `⟨al.nextVarId + k⟩` (`k < 3`) are disjoint from
    `OkVarAtFoldScope`, hoisted scalars, and all declared-buffer symbols/views. -/
theorem copyEdgeTmp_fresh {ctx : SimCtx} {rCur : LoopRef} {k : Nat} (hk : k < 3) :
    let w : Var := ⟨ctx.al.nextVarId + k⟩
    (∀ v, OkVarAtFoldScope ctx.fp rCur v → v ≠ w) ∧
    (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ w) ∧
    (∀ v, isDeclaredBuf ctx rCur [] v →
      v ≠ w ∧ inputSymForUse ctx.ap v ≠ w ∧ emitBackingSymForAlias ctx.al v ≠ w) := by
  intro w
  have hv := ctx.ha.resolved_valid
  have hFpGe : ctx.ap.nextVarId ≤ ctx.fp.nextVarId := ctx.hf.nextVarId_ge
  have hAlGe : ctx.fp.nextVarId ≤ ctx.al.nextVarId := ctx.hal.nextVarId_ge
  refine ⟨fun v hOk hEq => ?_, fun p hp hEq => ?_, fun v hd => ?_⟩
  · rcases hOk with hBase | ⟨a, sfi, mv, _, _, hFind, hOmv, hEqV⟩
    · have hLt := var_lt_nextVarId_of_okVar ctx.ha (ctx.ha.spec_eq ▸ hBase)
      have hId := congrArg Var.id hEq; dsimp only [w] at hId; omega
    · have hLt := (ctx.hf.origMinVars_range sfi (List.mem_of_find?_eq_some hFind) mv hOmv).2
      have hId := congrArg Var.id (hEqV.symm.trans hEq); dsimp only [w] at hId; omega
  · have hLt := (ctx.ha.hoisted_ids_range p hp).2
    have hId := congrArg Var.id hEq; dsimp only [w] at hId; omega
  · obtain ⟨vb, hfbV⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
    have hvbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbV
    have hVLt : v.id < ctx.ap.nextVarId := hvbM.2 ▸ bufSym_lt_nextVarId ctx.ha hvbM.1
    have hInLt : (inputSymForUse ctx.ap v).id < ctx.ap.nextVarId :=
      hvbM.2 ▸ inputSymForUse_lt_nextVarId ctx.ha hvbM.1
    refine ⟨fun h => by have := congrArg Var.id h; dsimp only [w] at this; omega,
      fun h => by have := congrArg Var.id h; dsimp only [w] at this; omega, ?_⟩
    unfold emitBackingSymForAlias
    cases hExt : extOutAliasBaseSym? ctx.al v with
    | some extU =>
      unfold extOutAliasBaseSym? at hExt; split at hExt
      · obtain ⟨j, _, rfl⟩ := Option.map_eq_some_iff.mp hExt
        intro hEq; have := congrArg Var.id hEq; dsimp only [w] at this; omega
      · cases hExt
    | none =>
      unfold AliasedPipeline.backingSymForAlias
      cases hSh : ctx.al.forest.sharedSym? v with
      | some sh =>
        dsimp only
        have hShMem : sh ∈ ctx.al.forest.sharedSyms.map Prod.snd := by
          unfold AliasForest.sharedSym? at hSh
          obtain ⟨⟨a, b⟩, hp, hEqB⟩ := Option.map_eq_some_iff.mp hSh
          dsimp only at hEqB; rw [← hEqB]
          exact List.mem_map.mpr ⟨(a, b), List.mem_of_find?_eq_some hp, rfl⟩
        have hLt := (ctx.hal.fresh_syms_range sh (List.mem_append_left _ hShMem)).2
        intro hEq; have := congrArg Var.id hEq; dsimp only [w] at this; omega
      | none =>
        dsimp only
        change inputSymForUse ctx.ap v ≠ w
        intro h; have := congrArg Var.id h; dsimp only [w] at this; omega

/-- Every buffer consumed by a func `sf` computed at `rCur` is declared at `(rCur, [])`. -/
theorem isDeclaredBuf_of_funcInput {ctx : SimCtx} {rCur : LoopRef}
    {sf : SanitizedFunc} {inp : FuncInput}
    (hsf : sf ∈ ctx.ap.sanFuncs) (hComp : ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hinp : inp ∈ sf.orig.inputs) :
    isDeclaredBuf ctx rCur [] inp.buffer := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  obtain ⟨b, hfb, _, _, _, _, hKind⟩ := hv.funcs_inputs_valid sf.orig hfMem inp hinp
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hNotOut := hv.outputs_sinks sf.orig hfMem inp hinp
  by_cases hIn : inp.buffer ∈ ctx.spec.inputs
  · exact .inl hIn
  · cases hcb : b.constant with
    | some cb => exact .inr (.inr (.inl ⟨b, hfb, by simp [hcb]⟩))
    | none =>
      obtain ⟨g, hg, og, hog, hgb⟩ := (hKind.resolve_left hIn).resolve_left (by simp [hcb])
      have hProd : ctx.spec.findProducer? b.sym = some g :=
        (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hg, og, hog, hgb.trans hbM.2.symm⟩
      have hInt : IsInternalBuf ctx.spec b := ⟨hbM.1, hbM.2 ▸ hIn, hbM.2 ▸ hNotOut, by simp [hcb], by simp [hProd]⟩
      have hAnc := (hv.storeAt_internal_valid b hbM.1 (hbM.2 ▸ hIn) (hbM.2 ▸ hNotOut) (by simp [hcb]) g hProd).2.2
        sf.orig hfMem ⟨inp, hinp, hbM.2.symm⟩
      exact .inr (.inr (.inr ⟨b, hfb, hInt, hComp ▸ hbM.2 ▸ hAnc, fun _ h => by cases h⟩))

/-- Every buffer produced by a func `sf` computed at `rCur` is declared at `(rCur, [])`. -/
theorem isDeclaredBuf_of_funcOutput {ctx : SimCtx} {rCur : LoopRef}
    {sf : SanitizedFunc} {o : FuncOutput}
    (hsf : sf ∈ ctx.ap.sanFuncs) (hComp : ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (ho : o ∈ sf.orig.outputs) :
    isDeclaredBuf ctx rCur [] o.buffer := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).orig_mem
  by_cases hOut : o.buffer ∈ ctx.spec.outputs
  · exact .inr (.inl hOut)
  · obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotIn : b.sym ∉ ctx.spec.inputs := fun hIn =>
      let ⟨_, _, _, hNoOut⟩ := hv.inputs_valid b.sym hIn
      hNoOut sf.orig hfMem o ho hbM.2.symm
    have hNotConst : b.constant.isNone = true := by
      cases hcb : b.constant with
      | none => rfl
      | some _ => exact absurd hbM.2.symm ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hcb]) sf.orig hfMem o ho)
    have hProd : ctx.spec.findProducer? b.sym = some sf.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, hbM.2.symm⟩
    have hInt : IsInternalBuf ctx.spec b := ⟨hbM.1, hNotIn, hbM.2 ▸ hOut, hNotConst, by simp [hProd]⟩
    have hAnc1 := (hv.storeAt_internal_valid b hbM.1 hNotIn (hbM.2 ▸ hOut) hNotConst sf.orig hProd).2.1
    have hAnc2 := (hv.func_scopes_valid sf.orig hfMem).2.2
    exact .inr (.inr (.inr ⟨b, hfb, hInt, hComp ▸ hbM.2 ▸ (hAnc1.trans hAnc2), fun _ h => by cases h⟩))

/-- Any executed copy edge has a mutable root output (`IsMutableRoot ctx o.buffer`). -/
theorem isMutableRoot_of_copyEdge {ctx : SimCtx} {sf : SanitizedFunc} {copyOp : Option CopyOpId}
    {isPadded : Bool} {o : FuncOutput} {sinp : SanitizedFuncInput} {idx : Nat}
    (hsf : sf ∈ ctx.ap.sanFuncs) (hk : sf.orig.kind = .copy copyOp isPadded)
    (ho : sf.orig.outputs = [o]) (hInp : sf.inputs[idx]? = some sinp)
    (hNotElim : isPadded = false → ctx.al.forest.isEliminatedEdge sf.orig.id idx = false) :
    IsMutableRoot ctx o.buffer := by
  have hv := ctx.ha.resolved_valid
  have hSfP := ctx.ha.sanFuncs_props sf hsf
  have hfMem := hSfP.orig_mem
  have hProd : ctx.spec.findProducer? o.buffer = some sf.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, by simp [ho], rfl⟩
  have hNotElimO : ctx.al.isEliminatedProducer o.buffer = false := by
    unfold AliasedPipeline.isEliminatedProducer AliasedPipeline.spec
    rw [ctx.ha.spec_eq, hProd]; dsimp only
    unfold AliasedPipeline.isEliminatedCopyFunc
    rw [hk]
    cases isPadded with
    | true => rfl
    | false =>
      have hIdxLt : idx < sf.orig.inputs.length := by
        have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
      cases hAll : (List.range sf.orig.inputs.length).all (fun i => ctx.al.forest.isEliminatedEdge sf.orig.id i) with
      | false => rfl
      | true =>
        have hT := List.all_eq_true.mp hAll idx (List.mem_range.mpr hIdxLt)
        rw [hNotElim rfl] at hT; cases hT
  by_cases hExt : o.buffer ∈ ctx.spec.outputs
  · exact ctx.isMutableRoot_of_extOut hExt
  · obtain ⟨bd, hfbd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
    have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
    have hNotIn : bd.sym ∉ ctx.spec.inputs := fun hIn =>
      let ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bd.sym hIn
      hNoOut sf.orig hfMem o (by simp [ho]) hbdM.2.symm
    have hNotConst : bd.constant.isNone = true := by
      cases hcb : bd.constant with
      | none => rfl
      | some _ => exact absurd hbdM.2.symm ((hv.buffers_disjoint_args_lets bd hbdM.1).2.2 (by simp [hcb]) sf.orig hfMem o (by simp [ho]))
    have hInt : IsInternalBuf ctx.spec bd :=
      ⟨hbdM.1, hNotIn, hbdM.2 ▸ hExt, hNotConst, by simp [hbdM.2, hProd]⟩
    exact hbdM.2 ▸ ctx.root_mutable_of_not_elim hInt (hbdM.2.symm ▸ hNotElimO)

theorem exprMentionsVarList_of_mem {v : Var} :
    ∀ {es : List Expr} {e : Expr}, e ∈ es → exprMentionsVar v e = true → exprMentionsVarList v es = true
  | [], _, h, _ => by cases h
  | x :: rest, e, h, hm => by
    simp only [exprMentionsVarList, Bool.or_eq_true]
    exact (List.mem_cons.mp h).elim (fun hEq => .inl (hEq ▸ hm)) (fun hr => .inr (exprMentionsVarList_of_mem hr hm))

private theorem mapM_evalPureInt_valRelOpt {fnEnv : PureExprEnv} {φ : AllocId → Option AllocId}
    {env₁ env₂ : Env} :
    ∀ {es : List Expr} {vs : List Int},
      (∀ e ∈ es, isPureExpr e = true) →
      (∀ e ∈ es, ∀ v, exprMentionsVar v e = true → ValRelOpt φ (env₁ v) (env₂ v)) →
      es.mapM (evalPureInt fnEnv env₁) = .ok vs →
      es.mapM (evalPureInt fnEnv env₂) = .ok vs
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h => by simp [List.mapM_nil, pure, Except.pure] at h
  | e :: rest, vs, hPure, hRel, hEv => by
    rw [List.mapM_cons] at hEv ⊢
    simp only [bind_except_eq_ok] at hEv
    obtain ⟨v, hE, hRest⟩ := hEv
    simp only [pure, Except.pure, Except.ok.injEq] at hRest
    obtain ⟨tail, hR, rfl⟩ := hRest
    have hpE := hPure e List.mem_cons_self
    have hEvE : evalExpr fnEnv (fun _ => false) env₁ {} e = .ok (.int v, {}) := by
      rw [evalExpr_eq_evalPureExpr hpE, evalPureInt_eq_ok_iff.mp hE]; rfl
    obtain ⟨_, rv2, hVR, hEvP2⟩ := evalExpr_of_valRelOpt hpE (hRel e List.mem_cons_self) hEvE
    cases rv2 with
    | int v2 =>
      have hEqV : v = v2 := by simpa [ValRel] using hVR
      subst hEqV
      have hInt2 : evalPureInt fnEnv env₂ e = .ok v := evalPureInt_eq_ok_iff.mpr hEvP2
      have hRec := mapM_evalPureInt_valRelOpt
        (fun x hx => hPure x (List.mem_cons_of_mem _ hx))
        (fun x hx => hRel x (List.mem_cons_of_mem _ hx)) hR
      rw [hInt2, hRec]; rfl
    | buf _ | ptr _ | task _ => simp [ValRel] at hVR

private theorem optSlice_shape_of_eval {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {xs : List (Option Expr)} {vals : List (Option Int)} {st₀ st₁ : RuntimeState},
      evalOptIntExprList fnEnv (fun _ => false) ρ st₀ xs = .ok (vals, st₁) →
      xs.length = vals.length ∧ ∀ d : Nat, (xs[d]?.bind id).isSome = (vals[d]?.bind id).isSome
  | [], [], _, _, _ => ⟨rfl, fun _ => rfl⟩
  | [], _ :: _, _, _, h => by simp [evalOptIntExprList] at h
  | none :: rest, vals, _, _, h => by
    simp only [evalOptIntExprList, bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨vs, st2⟩, hR, rfl, rfl⟩ := h
    obtain ⟨hL, hS⟩ := optSlice_shape_of_eval hR
    refine ⟨by simp [hL], fun d => ?_⟩
    cases d with | zero => rfl | succ d' => simpa using hS d'
  | some e :: rest, vals, _, _, h => by
    simp only [evalOptIntExprList, bind_except_eq_ok] at h
    obtain ⟨⟨rv, st2⟩, _, hR⟩ := h
    cases rv with
    | int v =>
      simp only [bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq] at hR
      obtain ⟨⟨vs, st3⟩, hRest, rfl, rfl⟩ := hR
      obtain ⟨hL, hS⟩ := optSlice_shape_of_eval hRest
      refine ⟨by simp [hL], fun d => ?_⟩
      cases d with | zero => rfl | succ d' => simpa using hS d'
    | buf _ | ptr _ | task _ => simp at hR

theorem evalPureBox_of_noCrop {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {bs : BoxExpr},
      bs.any (fun iv => iv.min.isSome || iv.max.isSome) = false →
      evalPureBox fnEnv ρ bs = .ok (List.replicate bs.length (none, none)) ∧
      ∀ c, MathBuf.CoordInOptBox (List.replicate bs.length (none, none)) c
  | [], _ => ⟨rfl, fun _ _ _ _ h => by simp at h⟩
  | iv :: rest, h => by
    simp only [List.any_cons, Bool.or_eq_false_iff, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none] at h
    rcases iv with ⟨lo?, hi?⟩; dsimp only at h
    obtain ⟨⟨rfl, rfl⟩, hRest⟩ := h
    obtain ⟨hEv, hDom⟩ := evalPureBox_of_noCrop hRest
    refine ⟨?_, fun c d lo hi hgd => by
      have hEq := List.eq_of_mem_replicate (List.mem_of_getElem? hgd)
      rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩
      exact ⟨(fun _ h => by cases h), (fun _ h => by cases h)⟩⟩
    simp only [evalPureBox, List.mapM_cons, evalPureInterval, bind, Except.bind, pure, Except.pure]
    simp only [evalPureBox] at hEv; rw [hEv]; rfl

/-! ### Section 2: `step_lowerCopy` (All 7 `LowerCopyPhase` Constructors) -/

private theorem sliceDim0_backing_of_notNull' {b : BufferVal} {x : Int}
    (hNN : (b.sliceDim 0 x).isNull = false) : (b.sliceDim 0 x).backing = b.backing := by
  by_cases hPos : 0 < b.dims.length
  · simp only [BufferVal.sliceDim, hPos, ↓reduceDIte, BufferVal.isNull, BufBacking.isNone] at hNN ⊢
    by_cases hC : b.dims[0].contains x = true
    · simp [hC]
    · simp [hC] at hNN
  · simp [BufferVal.sliceDim, hPos]

private theorem var_not_in_srcX {srcX : List Expr} {nxt : Nat} {v : Var}
    (hLt : exprMaxVarIdList srcX < nxt) (hGe : nxt ≤ v.id) :
    exprMentionsVarList v srcX = false := by
  by_contra hT; simp only [Bool.not_eq_false] at hT
  have := exprMentionsVarList_le_maxVarId v srcX hT; omega

private theorem loweredCopySpec_peel_none_of_cm
    {origEnv : Env} {origSrcBuf origDstBuf : BufferVal}
    {srcX : List Expr} {origDstX : List Var}
    {src dst d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} {x : Int}
    {dstBuf : BufferVal}
    (hSpec : LoweredCopySpec origEnv origSrcBuf origDstBuf none srcX origDstX src dst (d0 :: restX) none nxt env)
    (hDstLk : env.lookupBuf dst = some dstBuf)
    (hRange : CoordMapInRange dstBuf) :
    LoweredCopySpec origEnv origSrcBuf origDstBuf none srcX origDstX
      ⟨nxt⟩ ⟨nxt + 1⟩ restX none (nxt + 2)
      (((env.set ⟨nxt⟩ (.buf origSrcBuf)).set d0 (.int x)).set ⟨nxt + 1⟩ (.buf (dstBuf.sliceDim 0 x))) := by
  obtain ⟨dstBuf', pref, hDstLk', hLen, hCont, hCoord, hBind, _⟩ := hSpec.dst_rel
  rw [hDstLk, Option.some.injEq] at hDstLk'; subst dstBuf'
  have hD0Lt : d0.id < nxt := hSpec.dstX_lt d0 List.mem_cons_self
  have hNeTmpD0 : (⟨nxt⟩ : Var) ≠ d0 := fun h => by have := congrArg Var.id h; dsimp at this; omega
  have hNeDstTmp : (⟨nxt + 1⟩ : Var) ≠ ⟨nxt⟩ := fun h => by have := congrArg Var.id h; dsimp at this; omega
  refine
    { src_max_lt := by have := hSpec.src_max_lt; omega
      src_lt := by dsimp; omega
      dst_lt := by dsimp; omega
      dstX_lt := fun v hv => by have := hSpec.dstX_lt v (List.mem_cons_of_mem _ hv); omega
      pad_lt := fun _ h => by cases h
      src_lookup := by
        simp only [Env.lookupBuf, Env.set_ne _ _ hNeDstTmp.symm, Env.set_ne _ _ hNeTmpD0,
          Env.set_same, Option.bind_some, RuntimeVal.asBuf?]
      dst_rel := ⟨dstBuf.sliceDim 0 x, pref ++ [x], by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
        by simp at hLen ⊢; omega,
        fun c => by rw [sliceDim0_containsCoord_and_backing, hCont, List.append_assoc]; rfl,
        fun c hNN hC => by
          have hC1 : (!(dstBuf.sliceDim 0 x).isNull && (dstBuf.sliceDim 0 x).containsCoord c) = true := by
            rw [hNN, (containsCoord_iff _ _).mpr hC]; rfl
          rw [sliceDim0_containsCoord_and_backing, Bool.and_eq_true, Bool.not_eq_true'] at hC1
          have hOrig := hCoord (x :: c) hC1.1 ((containsCoord_iff _ _).mp hC1.2)
          exact ⟨(sliceDim0_backing_of_notNull' hNN).trans hOrig.1, by rw [sliceDim0_toAllocCoord hRange, hOrig.2, List.append_assoc]; rfl⟩,
        fun c v hv => by
          have h1 : (((env.set ⟨nxt⟩ (.buf origSrcBuf)).set d0 (.int x)).set ⟨nxt + 1⟩ (.buf (dstBuf.sliceDim 0 x))) v =
              (env.set d0 (.int x)) v := by
            have hNe1 : v ≠ ⟨nxt + 1⟩ := fun h => by rw [h, var_not_in_srcX hSpec.src_max_lt (by dsimp; omega)] at hv; cases hv
            have hNe2 : v ≠ ⟨nxt⟩ := fun h => by rw [h, var_not_in_srcX hSpec.src_max_lt (by dsimp; omega)] at hv; cases hv
            rw [Env.set_ne _ _ hNe1]
            by_cases hvd : v = d0
            · subst hvd; simp [Env.set_same]
            · simp [Env.set_ne _ _ hvd, Env.set_ne _ _ hNe2]
          rw [bindOutputCoords_env_congr h1, ← bindOutputCoords_cons_cons, hBind (x :: c) v hv, List.append_assoc]; rfl,
        trivial⟩ }

private theorem loweredCopySpec_peel_some_of_cm
    {origEnv : Env} {origSrcBuf origDstBuf origPadBuf : BufferVal}
    {srcX : List Expr} {origDstX : List Var}
    {src dst pv d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} {x : Int}
    {dstBuf padBuf : BufferVal}
    (hSpec : LoweredCopySpec origEnv origSrcBuf origDstBuf (some origPadBuf) srcX origDstX src dst (d0 :: restX) (some pv) nxt env)
    (hDstLk : env.lookupBuf dst = some dstBuf) (hPadLk : env.lookupBuf pv = some padBuf)
    (hRangeD : CoordMapInRange dstBuf) (hRangeP : CoordMapInRange padBuf) :
    LoweredCopySpec origEnv origSrcBuf origDstBuf (some origPadBuf) srcX origDstX
      ⟨nxt⟩ ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)
      (((((env.set ⟨nxt⟩ (.buf origSrcBuf)).set ⟨nxt + 2⟩ (.buf padBuf)).set d0 (.int x)).set
        ⟨nxt + 1⟩ (.buf (dstBuf.sliceDim 0 x))).set ⟨nxt + 3⟩ (.buf (padBuf.sliceDim 0 x))) := by
  obtain ⟨dstBuf', pref, hDstLk', hLen, hCont, hCoord, hBind, padBuf', hPadLk', hPCont, hPCoord⟩ := hSpec.dst_rel
  rw [hDstLk, Option.some.injEq] at hDstLk'; subst dstBuf'
  rw [hPadLk, Option.some.injEq] at hPadLk'; subst padBuf'
  have hD0Lt : d0.id < nxt := hSpec.dstX_lt d0 List.mem_cons_self
  have hNeSD : (⟨nxt⟩ : Var) ≠ ⟨nxt + 1⟩ := fun h => by have := congrArg Var.id h; dsimp at this; omega
  have hNeSP : (⟨nxt⟩ : Var) ≠ ⟨nxt + 2⟩ := fun h => by have := congrArg Var.id h; dsimp at this; omega
  have hNeSPS : (⟨nxt⟩ : Var) ≠ ⟨nxt + 3⟩ := fun h => by have := congrArg Var.id h; dsimp at this; omega
  have hNeSD0 : (⟨nxt⟩ : Var) ≠ d0 := fun h => by have := congrArg Var.id h; dsimp at this; omega
  have hNeDPS : (⟨nxt + 1⟩ : Var) ≠ ⟨nxt + 3⟩ := fun h => by have := congrArg Var.id h; dsimp at this; omega
  refine
    { src_max_lt := by have := hSpec.src_max_lt; omega
      src_lt := by dsimp; omega
      dst_lt := by dsimp; omega
      dstX_lt := fun v hv => by have := hSpec.dstX_lt v (List.mem_cons_of_mem _ hv); omega
      pad_lt := fun _ hp => by cases hp; dsimp; omega
      src_lookup := by
        simp only [Env.lookupBuf, Env.set_ne _ _ hNeSPS, Env.set_ne _ _ hNeSD, Env.set_ne _ _ hNeSD0,
          Env.set_ne _ _ hNeSP, Env.set_same, Option.bind_some, RuntimeVal.asBuf?]
      dst_rel := ⟨dstBuf.sliceDim 0 x, pref ++ [x],
        by simp only [Env.lookupBuf, Env.set_ne _ _ hNeDPS, Env.set_same, Option.bind_some, RuntimeVal.asBuf?],
        by simp at hLen ⊢; omega,
        fun c => by rw [sliceDim0_containsCoord_and_backing, hCont, List.append_assoc]; rfl,
        fun c hNN hC => by
          have hC1 : (!(dstBuf.sliceDim 0 x).isNull && (dstBuf.sliceDim 0 x).containsCoord c) = true := by
            rw [hNN, (containsCoord_iff _ _).mpr hC]; rfl
          rw [sliceDim0_containsCoord_and_backing, Bool.and_eq_true, Bool.not_eq_true'] at hC1
          have hOrig := hCoord (x :: c) hC1.1 ((containsCoord_iff _ _).mp hC1.2)
          exact ⟨(sliceDim0_backing_of_notNull' hNN).trans hOrig.1, by rw [sliceDim0_toAllocCoord hRangeD, hOrig.2, List.append_assoc]; rfl⟩,
        fun c v hv => by
          have hGt : ∀ w : Var, nxt ≤ w.id → v ≠ w := fun w hw hEq => by
            rw [hEq, var_not_in_srcX hSpec.src_max_lt hw] at hv; cases hv
          have h1 : (((((env.set ⟨nxt⟩ (.buf origSrcBuf)).set ⟨nxt + 2⟩ (.buf padBuf)).set d0 (.int x)).set
              ⟨nxt + 1⟩ (.buf (dstBuf.sliceDim 0 x))).set ⟨nxt + 3⟩ (.buf (padBuf.sliceDim 0 x))) v =
              (env.set d0 (.int x)) v := by
            rw [Env.set_ne _ _ (hGt ⟨nxt + 3⟩ (by dsimp; omega)), Env.set_ne _ _ (hGt ⟨nxt + 1⟩ (by dsimp; omega))]
            by_cases hvd : v = d0
            · subst hvd; simp [Env.set_same]
            · simp [Env.set_ne _ _ hvd, Env.set_ne _ _ (hGt ⟨nxt + 2⟩ (by dsimp; omega)),
                Env.set_ne _ _ (hGt ⟨nxt⟩ (by dsimp; omega))]
          rw [bindOutputCoords_env_congr h1, ← bindOutputCoords_cons_cons, hBind (x :: c) v hv, List.append_assoc]; rfl,
        ⟨padBuf.sliceDim 0 x, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
          fun c => by rw [sliceDim0_containsCoord_and_backing, hPCont, List.append_assoc]; rfl,
          fun c hNN hC => by
            have hC1 : (!(padBuf.sliceDim 0 x).isNull && (padBuf.sliceDim 0 x).containsCoord c) = true := by
              rw [hNN, (containsCoord_iff _ _).mpr hC]; rfl
            rw [sliceDim0_containsCoord_and_backing, Bool.and_eq_true, Bool.not_eq_true'] at hC1
            have hOrig := hPCoord (x :: c) hC1.1 ((containsCoord_iff _ _).mp hC1.2)
            exact ⟨(sliceDim0_backing_of_notNull' hNN).trans hOrig.1, by rw [sliceDim0_toAllocCoord hRangeP, hOrig.2, List.append_assoc]; rfl⟩⟩⟩ }

/-- Step helper for `ExecStmtSpec.lowerCopy` (all 7 `LowerCopyPhase` constructors). -/
theorem step_lowerCopy {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {rCur : LoopRef} {envRaw origEnv env : Env}
    {origSrcBuf origDstBuf : BufferVal} {origPadBuf? : Option BufferVal} {stmt : Stmt}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (cm : CopyEdgeMeta oc envRawRoot rCur envRaw origEnv origSrcBuf origDstBuf origPadBuf?)
    (hTag : StageTagFuncOk oc rCur tag? cm.sf.orig.id)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hPhase : LowerCopyPhase cm.copyOp (cm.sinp.bounds.map fun iv => iv.min.getD (.const 0))
      origEnv origSrcBuf origDstBuf origPadBuf? cm.o.dims stmt env)
    (hTid1 : 1 ≤ tid.id)
    (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running stmt env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hEnvCM : EnvCoordMapInRange env := (hCM tid.id _ hTid1 hAt).1
  cases hPhase with
  | @start src dst dstX pad? nxt env0 hSpec =>
    unfold lowerCopyStmt at hAt
    split at hAt
    · cases hStep with
      | step_copy hA _ _ _ _ =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        exact stepPostInv_setReturn hTidLt (fun _ h => .inl h)
      | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
    · cases dstX with
      | nil =>
        cases hStep with
        | step_copy hA _ _ _ _ =>
          rw [hA, Option.some.injEq] at hAt; cases hAt
          exact stepPostInv_setReturn hTidLt (fun _ h => .inl h)
        | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
      | cons d0 restX =>
        dsimp only at hAt; split at hAt
        · cases hStep with
          | step_copy hA _ _ _ _ =>
            rw [hA, Option.some.injEq] at hAt; cases hAt
            exact stepPostInv_setReturn hTidLt (fun _ h => .inl h)
          | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
        · cases pad? with
          | none =>
            dsimp only at hAt
            cases hStep with
            | @step_cloneBuffer _ _ _ _ _ _ _ srcBuf hA hLk =>
              rw [hA, Option.some.injEq] at hAt; cases hAt
              rw [hSpec.src_lookup, Option.some.injEq] at hLk; subst srcBuf
              have hPadN : origPadBuf? = none := by
                obtain ⟨_, _, _, _, _, _, _, hP⟩ := hSpec.dst_rel
                cases origPadBuf? with | none => rfl | some _ => exact False.elim hP
              subst hPadN
              exact stepPostInv_setRunning (sh' := cs.shared) hTidLt
                (.lowerCopy cm hTag (.afterSrcCloneNone hSpec rfl))
                (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
            | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
          | some pv =>
            dsimp only at hAt
            cases hStep with
            | @step_cloneBuffer _ _ _ _ _ _ _ srcBuf hA hLk =>
              rw [hA, Option.some.injEq] at hAt; cases hAt
              rw [hSpec.src_lookup, Option.some.injEq] at hLk; subst srcBuf
              exact stepPostInv_setRunning (sh' := cs.shared) hTidLt
                (.lowerCopy cm hTag (.afterSrcClonePad hSpec))
                (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
            | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | @afterSrcCloneNone src dst d0 restX nxt env0 hSpec hPadN =>
    subst hPadN
    cases hStep with
    | step_loop_serial hA _ _ _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact stepPostInv_setReturn hTidLt fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .loopNextSpec hTagPh fun x _ =>
          .lowerCopy cm hTag (.atLoopBodyNone hSpec rfl))) .inl
    | step_loop_parallel hA hEvMw _ _ _ hMwGt _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      simp [Stmt.loopSerial, evalIntExpr, evalExpr] at hEvMw
      rcases hEvMw with ⟨rfl, _⟩; omega
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | @afterSrcClonePad src dst pv d0 restX nxt env0 hSpec =>
    cases hStep with
    | @step_cloneBuffer _ _ _ _ _ _ _ padBuf hA hLk =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      have hPvNe : pv ≠ ⟨nxt⟩ := fun h => by have := hSpec.pad_lt pv rfl; rw [h] at this; dsimp at this; omega
      rw [Env.lookupBuf, Env.set_ne env0 _ hPvNe] at hLk
      exact stepPostInv_setRunning (sh' := cs.shared) hTidLt
        (.lowerCopy cm hTag (.afterPadClone hSpec hLk))
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | @afterPadClone src dst pv d0 restX nxt env0 padBuf hSpec hPadLk =>
    cases hStep with
    | step_loop_serial hA _ _ _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact stepPostInv_setReturn hTidLt fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .loopNextSpec hTagPh fun x _ =>
          .lowerCopy cm hTag (.atLoopBodyPad hSpec hPadLk))) .inl
    | step_loop_parallel hA hEvMw _ _ _ hMwGt _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      simp [Stmt.loopSerial, evalIntExpr, evalExpr] at hEvMw
      rcases hEvMw with ⟨rfl, _⟩; omega
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | @atLoopBodyNone src dst d0 restX nxt env0 x hSpec hPadN =>
    subst hPadN
    cases hStep with
    | @step_sliceDim _ _ _ _ _ _ _ _ _ dstBuf x' sh₁ hA hLk hEvAt =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      have hXEq : x' = x := by
        simp only [evalIntExpr, evalExpr, Env.set_same, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hEvAt
        exact hEvAt.1.symm
      subst hXEq
      have hDstNeD0 : dst ≠ d0 := fun h => by rw [h, Env.lookupBuf, Env.set_same] at hLk; simp [RuntimeVal.asBuf?] at hLk
      have hDstNeNxt : dst ≠ ⟨nxt⟩ := fun h => by have := hSpec.dst_lt; rw [h] at this; dsimp at this; omega
      have hDstLk0 : env0.lookupBuf dst = some dstBuf := by
        rw [Env.lookupBuf, Env.set_ne _ _ hDstNeD0, Env.set_ne _ _ hDstNeNxt] at hLk; exact hLk
      have hRange : CoordMapInRange dstBuf := envCoordMapInRange_lookupBuf hEnvCM hLk
      exact stepPostInv_setRunning hTidLt
        (.lowerCopy cm hTag (.start (loweredCopySpec_peel_none_of_cm hSpec hDstLk0 hRange)))
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | @atLoopBodyPad src dst pv d0 restX nxt env0 padBuf x hSpec hPadLk =>
    cases hStep with
    | @step_sliceDim _ _ _ _ _ _ _ _ _ dstBuf x' sh₁ hA hLk hEvAt =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      have hXEq : x' = x := by
        simp only [evalIntExpr, evalExpr, Env.set_same, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hEvAt
        exact hEvAt.1.symm
      subst hXEq
      have hDstNeD0 : dst ≠ d0 := fun h => by rw [h, Env.lookupBuf, Env.set_same] at hLk; simp [RuntimeVal.asBuf?] at hLk
      have hDstNeNxt : dst ≠ ⟨nxt⟩ := fun h => by have := hSpec.dst_lt; rw [h] at this; dsimp at this; omega
      have hDstNeNxt2 : dst ≠ ⟨nxt + 2⟩ := fun h => by have := hSpec.dst_lt; rw [h] at this; dsimp at this; omega
      have hDstLk0 : env0.lookupBuf dst = some dstBuf := by
        rw [Env.lookupBuf, Env.set_ne _ _ hDstNeD0, Env.set_ne _ _ hDstNeNxt2, Env.set_ne _ _ hDstNeNxt] at hLk; exact hLk
      have hRangeD : CoordMapInRange dstBuf := envCoordMapInRange_lookupBuf hEnvCM hLk
      exact stepPostInv_setRunning hTidLt
        (.lowerCopy cm hTag (.afterDstSlicePad hSpec hDstLk0 hRangeD hPadLk))
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | @afterDstSlicePad src dst pv d0 restX nxt env0 dstBuf padBuf x hSpec hDstLk0 hRangeD hPadLk =>
    cases hStep with
    | @step_sliceDim _ _ _ _ _ _ _ _ _ padBuf' x' sh₁ hA hLk hEvAt =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      have hD0Ne1 : d0 ≠ ⟨nxt + 1⟩ := fun h => by have := hSpec.dstX_lt d0 List.mem_cons_self; rw [h] at this; dsimp at this; omega
      have hXEq : x = x' := by
        simp only [evalIntExpr, evalExpr, Env.set_ne _ _ hD0Ne1, Env.set_same, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hEvAt
        exact hEvAt.1
      subst hXEq
      have hP2Ne1 : (⟨nxt + 2⟩ : Var) ≠ ⟨nxt + 1⟩ := fun h => by have := congrArg Var.id h; dsimp at this; omega
      have hP2NeD0 : (⟨nxt + 2⟩ : Var) ≠ d0 := fun h => by have := hSpec.dstX_lt d0 List.mem_cons_self; rw [← h] at this; dsimp at this; omega
      have hPadEq : padBuf = padBuf' := by
        have hLk2 : ((((env0.set ⟨nxt⟩ (.buf origSrcBuf)).set ⟨nxt + 2⟩ (.buf padBuf)).set d0 (.int x)).set
            ⟨nxt + 1⟩ (.buf (dstBuf.sliceDim 0 x))).lookupBuf ⟨nxt + 2⟩ = some padBuf := by
          simp only [Env.lookupBuf, Env.set_ne _ _ hP2Ne1, Env.set_ne _ _ hP2NeD0, Env.set_same, Option.bind_some, RuntimeVal.asBuf?]
        exact Option.some.inj (hLk2.symm.trans hLk)
      subst hPadEq
      have hRangeP : CoordMapInRange padBuf := envCoordMapInRange_lookupBuf hEnvCM hLk
      cases origPadBuf? with
      | none =>
        obtain ⟨_, _, _, _, _, _, _, hP⟩ := hSpec.dst_rel; exact False.elim hP
      | some origPadBuf =>
        exact stepPostInv_setRunning hTidLt
          (.lowerCopy cm hTag (.start (loweredCopySpec_peel_some_of_cm hSpec hDstLk0 hPadLk hRangeD hRangeP)))
          (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

/-! ### Section 3: `CopyEdgeMeta` Construction & `step_copyEdge` -/

/-- Construct `CopyEdgeMeta` once source crop, output crop, and optional output slice are bound. -/
def copyEdgeMeta_of_atOutSlice {oc : OracleLoopCtx} {envRawRoot env envRaw origEnv : Env}
    {rCur : LoopRef} {sf : SanitizedFunc} {copyOp : Option CopyOpId} {isPadded : Bool}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {idx : Nat} {padSym? : Option Var}
    {srcBuf dstBuf0 dstAC dstFinal : BufferVal} {origPadBuf? : Option BufferVal}
    {outCropBox : List (Option Int × Option Int)} {sliceVals : List (Option Int)} {M : Var → Bool}
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hk : sf.orig.kind = .copy copyOp isPadded) (ho : sf.orig.outputs = [o])
    (hInp : sf.inputs[idx]? = some sinp)
    (hNotElim : isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧ padSym? = none)
    (hPadInv : match isPadded, origPadBuf? with
      | false, none => True
      | true, some padBuf => idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧
          OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw padInp.orig.buffer padBuf
      | _, _ => False)
    (hSc : ScopeScalarEnvOk oc.ctx oc.φ oc.rRoot envRawRoot rCur env envRaw M)
    (hRootCrops : RootCropsEvalOk oc envRawRoot rCur [])
    (hOwnedRaw : OwnedRawEvalOk oc rCur [] envRaw)
    (hOrigAg : ∀ v, OkVarAtFoldScope oc.ctx.fp rCur v → origEnv v = env v)
    (hBoundsM : ∀ e ∈ sinp.bounds.map (fun iv => iv.min.getD (.const 0)), ∀ v, exprMentionsVar v e = true → M v = true)
    (hSrcView : OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer srcBuf)
    (hSrcInCrop : IsMutableRoot oc.ctx sinp.orig.buffer →
      !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true →
      ∀ cSrc, srcBuf.ContainsCoord cSrc →
        ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
          MathBuf.CoordInOptBox inCropBox cSrc)
    (hDstCur : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false o.buffer dstBuf0)
    (hEvOC : evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.outputCrop = .ok outCropBox)
    (hDstAC : if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
        then dstAC = dstBuf0.cropBuffer outCropBox else dstAC = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c)
    (hEvOS : evalOptIntExprList oc.ctx.opEnv.exprFns (fun _ => false) oc.ctx.sanEnv {} sinp.outputSlice = .ok (sliceVals, {}))
    (hDstFinal : if sinp.outputSlice.any Option.isSome
        then dstFinal = dstAC.sliceBuffer sliceVals else dstFinal = dstAC) :
    CopyEdgeMeta oc envRawRoot rCur envRaw origEnv srcBuf dstFinal origPadBuf? :=
  { sf := sf, hSfMem := hsf, hComp := hComp, hAncRoot := hSc.hAncRoot, hFoldInt := hSc.hFoldInt,
    hAg0 := hSc.hAg0, hAncLV := hSc.hAncLV, hAgRoot := hSc.hAgRoot,
    hRootCrops := hRootCrops, hOwnedRaw := hOwnedRaw,
    o := o, hOut := ho, sinp := sinp, idx := idx, hInp := hInp,
    isPadded := isPadded, copyOp := copyOp, hKind := hk, hNotElim := fun hf => (hNotElim hf).1,
    hPadSpec := by cases isPadded <;> cases origPadBuf? <;> exact hPadInv,
    hSrcView := hSrcView, hSrcInCrop := hSrcInCrop, dstBuf0 := dstBuf0, hDstCur := hDstCur,
    outCropBox := outCropBox, hEvOC := hEvOC, sliceVals := sliceVals, hEvOS := hEvOS,
    hDstLift := fun cF hNNF hContF => by
      have hv := oc.ctx.ha.resolved_valid
      have hSfP := oc.ctx.ha.sanFuncs_props sf hsf
      have hfMem := hSfP.orig_mem
      have hIdxLt : idx < sf.orig.inputs.length := by
        have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
      have hInpP := hSfP.inputProps idx sinp sf.orig.inputs[idx] hInp (List.getElem?_eq_getElem hIdxLt)
      obtain ⟨bd, hfbd, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
      obtain ⟨hOCLen0, hOSLen0, _⟩ := hInOutValid sf.orig.inputs[idx] (List.getElem_mem hIdxLt)
      have hMut := isMutableRoot_of_copyEdge hsf hk ho hInp (fun hf => (hNotElim hf).1)
      obtain ⟨hNb0, hRk0Fn⟩ := hDstCur.hMutMeta hMut
      have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
      obtain ⟨nbd, hfnO, hNbdV⟩ := oc.ctx.ha.nodes_complete bd hbdM.1
      have hRk0 : dstBuf0.rank = bd.dims.length := by rw [← hNbdV.expr_eq]; exact hRk0Fn nbd (hbdM.2 ▸ hfnO)
      have hOCLen : outCropBox.length ≤ dstBuf0.rank := by
        rw [(evalPureBox_eq_ok_iff.mp hEvOC).1, hInpP.outputCrop_len, hRk0]; exact hOCLen0
      have hCropProps : (∀ c, dstAC.ContainsCoord c ↔ dstBuf0.ContainsCoord c ∧ MathBuf.CoordInOptBox outCropBox c) ∧
          (∀ c, dstAC.ContainsCoord c → dstAC.backing = dstBuf0.backing) ∧
          (∀ c, dstAC.toAllocCoord c = dstBuf0.toAllocCoord c) ∧
          dstAC.rank = dstBuf0.rank ∧ CoordMapInRange dstAC := by
        by_cases hOC : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) = true
        · simp only [hOC, ↓reduceIte] at hDstAC; subst dstAC
          obtain ⟨hCont, hBkC⟩ := cropBuffer_containsCoord_and_backing hOCLen fun d _ _ hgd _ => by
            have hd : d < dstBuf0.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hOCLen; omega
            unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hNb0 _ (List.getElem_mem hd)
          exact ⟨hCont, hBkC, fun c => by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap], cropBuffer_rank dstBuf0 outCropBox,
            coordMapInRange_cropBuffer hDstCur.hCM outCropBox⟩
        · simp only [hOC, Bool.false_eq_true, ↓reduceIte] at hDstAC; obtain ⟨rfl, hAllIn⟩ := hDstAC
          exact ⟨fun c => ⟨fun h => ⟨h, hAllIn c⟩, fun h => h.1⟩, fun _ _ => rfl, fun _ => rfl, rfl, hDstCur.hCM⟩
      obtain ⟨hSlLenEq, hSlShape⟩ := optSlice_shape_of_eval hEvOS
      have hSlLen : sliceVals.length ≤ dstAC.rank := by
        rw [hCropProps.2.2.2.1, ← hSlLenEq, hInpP.outputSlice_len, hRk0]; exact hOSLen0
      have hSrcPure : ∀ e ∈ sinp.bounds.map (fun iv => iv.min.getD (.const 0)), isPureExpr e = true := fun e he => by
        obtain ⟨iv, hiv, rfl⟩ := List.mem_map.mp he
        cases hm : iv.min with | none => rfl | some e0 => exact ((hInpP.bounds_safe iv hiv).1 e0 hm).1
      have hSrcSafe : ∀ e ∈ sinp.bounds.map (fun iv => iv.min.getD (.const 0)),
          ∀ v, exprMentionsVar v e = true → OkVarAtFoldScope oc.ctx.fp rCur v := fun e he v hvM => by
        obtain ⟨iv, hiv, rfl⟩ := List.mem_map.mp he
        cases hm : iv.min with
        | none => simp [hm, exprMentionsVar] at hvM
        | some e0 =>
          rw [hm, Option.getD_some] at hvM
          exact .inl (okVarAtScope_mono (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hSc.hrCur)
            (oc.ctx.ha.spec_eq.symm ▸ (hInpP.bounds_safe iv hiv).1 e0 hm |>.2.2 v hvM))
      by_cases hOS : sinp.outputSlice.any Option.isSome = true
      · simp only [hOS, ↓reduceIte] at hDstFinal ⊢; subst dstFinal
        obtain ⟨_, _, hSlBk, hSlCoord, hSlCont⟩ := sliceBuffer_props hSlLen hCropProps.2.2.2.2
        split at hSlBk; swap
        · simp [BufferVal.isNull, hSlBk, BufBacking.isNone] at hNNF
        rename_i hAllSl
        have hBkEqSl : (dstAC.sliceBuffer sliceVals).backing = dstAC.backing := hSlBk
        have hSlIn : ∀ d v, sliceVals[d]? = some (some v) → (dstAC.dim d).Contains v := fun d v hdv => by
          obtain ⟨hd, hEq⟩ := List.getElem?_eq_some_iff.mp hdv
          have hM := List.all_eq_true.mp hAllSl (some v, d) (List.mem_iff_getElem.mpr ⟨d, by simp [hd], by simp [hEq]⟩)
          exact (DimVal.contains_iff _ _).mp hM
        have hContAC : dstAC.ContainsCoord (insertSlicedCoords sliceVals cF) := (hSlCont cF).mp ⟨hContF, hSlIn⟩
        have hCont0 := (hCropProps.1 _).mp hContAC
        refine ⟨(hCropProps.2.1 _ hContAC).symm.trans hBkEqSl.symm, (hSlCoord cF).trans (hCropProps.2.2.1 _),
          hCont0.1, hCont0.2, fun d v hdv => insertSlicedCoords_getD_some sliceVals cF d v hdv, fun cSrc hEvSrc => ?_⟩
        refine mapM_evalPureInt_valRelOpt (φ := oc.φ) hSrcPure (fun e he v hvM => ?_) hEvSrc
        by_cases hvO : v ∈ o.dims
        · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hvO
          have hkAt : o.dims[k]? = some v := by rw [List.getElem?_eq_getElem hk, hgk]
          rw [bindOutputCoords_getElem origEnv hDimsNd _ hkAt, bindOutputCoords_getElem envRaw hDimsNd _ hkAt,
            dropSlicedCoords_insertSlicedCoords sinp.outputSlice sliceVals cF hSlLenEq hSlShape k]
          exact rfl
        · rw [bindOutputCoords_not_mem origEnv o.dims _ hvO, bindOutputCoords_not_mem envRaw o.dims _ hvO,
            hOrigAg v (hSrcSafe e he v hvM)]
          exact hSc.hValAg v (hBoundsM e he v hvM) (hSrcSafe e he v hvM)
      · simp only [hOS, Bool.false_eq_true, ↓reduceIte] at hDstFinal ⊢; subst dstFinal
        have hSlAllNone : sinp.outputSlice.all Option.isNone = true := by
          refine List.all_eq_true.mpr fun s? hs? => ?_
          cases s? with
          | none => rfl
          | some e =>
            have hA : sinp.outputSlice.any Option.isSome = true := List.any_eq_true.mpr ⟨some e, hs?, rfl⟩
            exact absurd hA hOS
        have hCont0 := (hCropProps.1 cF).mp hContF
        refine ⟨(hCropProps.2.1 cF hContF).symm, hCropProps.2.2.1 cF, hCont0.1, hCont0.2,
          fun d v hdv => by
            have h1 := hSlShape d; rw [hdv] at h1; simp only [Option.bind_some, id_eq, Option.isSome_some] at h1
            cases hs? : sinp.outputSlice[d]? with
            | none => simp [hs?] at h1
            | some x? =>
              have hN := List.all_eq_true.mp hSlAllNone x? (List.mem_of_getElem? hs?)
              rw [hs?] at h1; cases x? <;> simp at hN h1,
          fun cSrc hEvSrc => ?_⟩
        refine mapM_evalPureInt_valRelOpt (φ := oc.φ) hSrcPure (fun e he v hvM => ?_) hEvSrc
        by_cases hvO : v ∈ o.dims
        · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hvO
          have hkAt : o.dims[k]? = some v := by rw [List.getElem?_eq_getElem hk, hgk]
          rw [bindOutputCoords_getElem origEnv hDimsNd _ hkAt, bindOutputCoords_getElem envRaw hDimsNd _ hkAt,
            dropSlicedCoords_of_all_none hSlAllNone cF]
          exact rfl
        · rw [bindOutputCoords_not_mem origEnv o.dims _ hvO, bindOutputCoords_not_mem envRaw o.dims _ hvO,
            hOrigAg v (hSrcSafe e he v hvM)]
          exact hSc.hValAg v (hBoundsM e he v hvM) (hSrcSafe e he v hvM),
    hPadLift := fun hIsPad padBuf hPadEq cF hContF => by
      subst hIsPad; subst hPadEq
      have hv := oc.ctx.ha.resolved_valid
      have hSfP := oc.ctx.ha.sanFuncs_props sf hsf
      have hfMem := hSfP.orig_mem
      have hIdxLt : idx < sf.orig.inputs.length := by
        have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
      have hInpP := hSfP.inputProps idx sinp sf.orig.inputs[idx] hInp (List.getElem?_eq_getElem hIdxLt)
      obtain ⟨bd, hfbd, _, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
      obtain ⟨hOCLen0, _, _⟩ := hInOutValid sf.orig.inputs[idx] (List.getElem_mem hIdxLt)
      have hMut := isMutableRoot_of_copyEdge hsf hk ho hInp (fun hf => (hNotElim hf).1)
      obtain ⟨hNb0, hRk0Fn⟩ := hDstCur.hMutMeta hMut
      have hbdM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
      obtain ⟨nbd, hfnO, hNbdV⟩ := oc.ctx.ha.nodes_complete bd hbdM.1
      have hRk0 : dstBuf0.rank = bd.dims.length := by rw [← hNbdV.expr_eq]; exact hRk0Fn nbd (hbdM.2 ▸ hfnO)
      have hOCLen : outCropBox.length ≤ dstBuf0.rank := by
        rw [(evalPureBox_eq_ok_iff.mp hEvOC).1, hInpP.outputCrop_len, hRk0]; exact hOCLen0
      obtain ⟨srcI0, _, _, _, _, hInps0, _, hSlNone0, _⟩ := (hv.copy_struct sf.orig hfMem copyOp true hk).2.2.1 rfl
      obtain ⟨rfl, padInp, hInpsS, _⟩ := hPadInv
      have hSlF : sinp.outputSlice.any Option.isSome = false := by
        cases hA : sinp.outputSlice.any Option.isSome with
        | false => rfl
        | true =>
          obtain ⟨x?, hxM, hxS⟩ := List.any_eq_true.mp hA
          obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hxM
          have hSh := (hSfP.inputProps 0 sinp srcI0 (by simp [hInpsS]) (by simp [hInps0])).outputSlice_isSome d
          rw [List.getElem?_eq_getElem hd, hgd] at hSh
          cases hO : srcI0.outputSlice[d]? with
          | none => rw [hO] at hSh; cases x? <;> simp at hxS hSh
          | some ox? =>
            have hN := List.all_eq_true.mp hSlNone0 ox? (List.mem_of_getElem? hO)
            rw [hO] at hSh; cases ox? <;> cases x? <;> simp at hxS hN hSh
      simp only [hSlF, Bool.false_eq_true, ↓reduceIte] at hDstFinal; subst dstFinal
      by_cases hOC : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) = true
      · simp only [hOC, ↓reduceIte] at hDstAC; subst dstAC
        obtain ⟨hCont, _⟩ := cropBuffer_containsCoord_and_backing hOCLen fun d _ _ hgd _ => by
          have hd : d < dstBuf0.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hOCLen; omega
          unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hNb0 _ (List.getElem_mem hd)
        exact ((hCont cF).mp hContF).1
      · simp only [hOC, Bool.false_eq_true, ↓reduceIte] at hDstAC; exact hDstAC.1 ▸ hContF }

private theorem step_copyEdge_atOutSlice {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {loc : LocalAllocMap} {sf : SanitizedFunc} {copyOp : Option CopyOpId} {isPadded : Bool}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {idx : Nat} {padSym? : Option Var}
    {srcBuf dstBuf0 dstAC : BufferVal} {outCropBox : List (Option Int × Option Int)} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hk : sf.orig.kind = .copy copyOp isPadded) (ho : sf.orig.outputs = [o])
    (hInp : sf.inputs[idx]? = some sinp)
    (hNotElim : isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧ padSym? = none)
    (hPad : isPadded = true → idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ padSym? = some padInp.orig.buffer)
    (hTag : StageTagFuncOk oc rCur tag? sf.orig.id)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hLkSrc : env.lookupBuf (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
        then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) = some srcBuf)
    (hSrcView : OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer srcBuf)
    (hSrcInCrop : IsMutableRoot oc.ctx sinp.orig.buffer →
      !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true →
      ∀ cSrc, srcBuf.ContainsCoord cSrc →
        ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
          MathBuf.CoordInOptBox inCropBox cSrc)
    (hDstCur : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false o.buffer dstBuf0)
    (hLkDstAC : env.lookupBuf (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
        then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer) = some dstAC)
    (hEvOC : evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.outputCrop = .ok outCropBox)
    (hDstAC : if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
        then dstAC = dstBuf0.cropBuffer outCropBox else dstAC = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c)
    (hNxt : stmtMaxVarId (copyEdgeS1 oc copyOp o sinp padSym?) < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] []
      (stmtMentionsVar · (copyEdgeS1 oc copyOp o sinp padSym?)))
    (hTid1 : 1 ≤ tid.id) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux (copyEdgeS1 oc copyOp o sinp padSym?) nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hSfP := oc.ctx.ha.sanFuncs_props sf hsf
  have hIdxLt : idx < sf.orig.inputs.length := by
    have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps idx sinp sf.orig.inputs[idx] hInp (List.getElem?_eq_getElem hIdxLt)
  have hPadLookup : ∃ origPadBuf? : Option BufferVal,
      (match padSym?.map (inputSymForUse oc.ctx.ap), origPadBuf? with
       | none, none => True | some pv, some pb => env.lookupBuf pv = some pb | _, _ => False) ∧
      (match isPadded, origPadBuf? with
       | false, none => True
       | true, some padBuf => idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧
           OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw padInp.orig.buffer padBuf
       | _, _ => False) ∧
      (∀ pv pb, padSym?.map (inputSymForUse oc.ctx.ap) = some pv → origPadBuf? = some pb →
        pv ≠ ⟨oc.ctx.al.nextVarId + 2⟩) := by
    cases isPadded with
    | false =>
      obtain ⟨_, rfl⟩ := hNotElim rfl
      exact ⟨none, trivial, trivial, fun _ _ h => by cases h⟩
    | true =>
      obtain ⟨rfl, padInp, hInpsS, rfl⟩ := hPad rfl
      have hPadIn : padInp.orig ∈ sf.orig.inputs := by
        have hLt1 : 1 < sf.orig.inputs.length := by have := hSfP.inputs_len; rw [hInpsS] at this; simp at this; omega
        have hP1 := hSfP.inputProps 1 padInp sf.orig.inputs[1] (by simp [hInpsS]) (List.getElem?_eq_getElem hLt1)
        exact hP1.orig_eq ▸ List.getElem_mem hLt1
      have hDeclP := isDeclaredBuf_of_funcInput hsf hComp hPadIn
      have hMentP : stmtMentionsVar (inputSymForUse oc.ctx.ap padInp.orig.buffer) (copyEdgeS1 oc copyOp o sinp (some padInp.orig.buffer)) = true := by
        unfold copyEdgeS1 copyEdgeS0; dsimp only; split <;> simp [stmtMentionsVar]
      obtain ⟨padBuf, hLkP, hViewP⟩ := hEnv.hBuf.hInUse padInp.orig.buffer hDeclP hMentP
      exact ⟨some padBuf, hLkP, ⟨rfl, padInp, hInpsS, hViewP.hOuterView⟩, fun pv _ hpv _ => by
        injection hpv with hEq; subst pv
        exact (copyEdgeTmp_fresh (rCur := rCur) (k := 2) (by omega)).2.2 padInp.orig.buffer hDeclP |>.2.1⟩
  obtain ⟨origPadBuf?, hPadLk0, hPadInv, hPadNe2⟩ := hPadLookup
  have hBoundsM : ∀ e ∈ sinp.bounds.map (fun iv => iv.min.getD (.const 0)),
      ∀ v, exprMentionsVar v e = true → stmtMentionsVar v (copyEdgeS1 oc copyOp o sinp padSym?) = true := fun e he v hvM => by
    have hL : exprMentionsVarList v (sinp.bounds.map fun iv => iv.min.getD (.const 0)) = true :=
      exprMentionsVarList_of_mem he hvM
    unfold copyEdgeS1 copyEdgeS0; dsimp only; split <;> simp [stmtMentionsVar, hL]
  unfold copyEdgeS1 at hNxt hEnv hAt; dsimp only at hNxt hEnv hAt
  cases hOS : sinp.outputSlice.any Option.isSome with
  | true =>
    simp only [hOS, ↓reduceIte] at hNxt hEnv hAt
    simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_sliceBuffer _ _ _ _ _ _ _ _ dstBuf' sliceVals sh₁ hA hLk hEvSl =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      rw [hLkDstAC, Option.some.injEq] at hLk; subst dstBuf'
      have hSlSafeR : ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → OkVarAtFoldScope oc.ctx.fp rCur v := fun v hvM =>
        .inl (okVarAtScope_mono (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt)
          (oc.ctx.ha.spec_eq.symm ▸ hInpP.outputSlice_safe.2.2 v hvM))
      obtain ⟨_, hEvSlRaw⟩ := evalOptIntExprList_of_valRelOpt hInpP.outputSlice_safe.1
        (fun v hvM => hEnv.hSc.hValAg v (by simp [stmtMentionsVar, hvM]) (hSlSafeR v hvM)) hEvSl
      have hEvSlSan : evalOptIntExprList oc.ctx.opEnv.exprFns (fun _ => false) oc.ctx.sanEnv {} sinp.outputSlice = .ok (sliceVals, {}) :=
        (evalOptIntExprList_agreeOn (fnEnv := oc.ctx.opEnv.exprFns) (td := fun _ => false) {} sinp.outputSlice fun v hvM =>
          (hEnv.hSc.hAg0 v (hInpP.outputSlice_safe.2.2 v hvM)).symm).trans hEvSlRaw
      have hFr2 := copyEdgeTmp_fresh (ctx := oc.ctx) (rCur := rCur) (k := 2) (by omega)
      let env' := env.set ⟨oc.ctx.al.nextVarId + 2⟩ (.buf (dstAC.sliceBuffer sliceVals))
      let cm := copyEdgeMeta_of_atOutSlice (origEnv := env') (origPadBuf? := origPadBuf?) (dstFinal := dstAC.sliceBuffer sliceVals)
        hsf hComp hk ho hInp hNotElim (by cases isPadded <;> cases origPadBuf? <;> exact hPadInv) hEnv.hSc
        hEnv.hRootCrops hEnv.hOwnedRaw
        (fun v hv => Env.set_ne env (.buf (dstAC.sliceBuffer sliceVals)) (hFr2.1 v hv))
        (fun e he v hvM => by
          have h1 := hBoundsM e he v hvM; unfold copyEdgeS1 at h1; dsimp only at h1; simp only [hOS, ↓reduceIte] at h1; exact h1)
        hSrcView hSrcInCrop hDstCur hEvOC hDstAC hEvSlSan (by simp [hOS])
      have hSrcNe2 : (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) ≠ ⟨oc.ctx.al.nextVarId + 2⟩ := by
        split
        · intro h; have := congrArg Var.id h; dsimp at this; omega
        · exact (hFr2.2.2 sinp.orig.buffer (isDeclaredBuf_of_funcInput hsf hComp (hInpP.orig_eq ▸ List.getElem_mem hIdxLt))).2.1
      have hLkSrc' : env'.lookupBuf (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) = some srcBuf := by
        dsimp only [env']; rw [Env.lookupBuf, Env.set_ne env _ hSrcNe2]; exact hLkSrc
      have hLkDst' : env'.lookupBuf ⟨oc.ctx.al.nextVarId + 2⟩ = some (dstAC.sliceBuffer sliceVals) := by
        simp [env', Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]
      have hNxtS0 : stmtMaxVarId (.copyStmt copyOp
          (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
            then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sinp.bounds.map fun iv => iv.min.getD (.const 0)) ⟨oc.ctx.al.nextVarId + 2⟩ o.dims
          (padSym?.map (inputSymForUse oc.ctx.ap))) < nxt := by
        simp only [stmtMaxVarId] at hNxt
        have h1 : stmtMaxVarId (copyEdgeS0 oc copyOp o sinp padSym?) < nxt := by omega
        unfold copyEdgeS0 at h1; dsimp only at h1; simp only [hOS, ↓reduceIte] at h1; exact h1
      have hSpec := loweredCopySpec_init (padBuf? := origPadBuf?) hNxtS0 hLkSrc' hLkDst' (by
        cases padSym? with
        | none => cases origPadBuf? <;> [trivial; exact False.elim hPadLk0]
        | some ps => cases origPadBuf? with
          | none => exact False.elim hPadLk0
          | some pb =>
            dsimp only [env', Option.map_some]
            rw [Env.lookupBuf, Env.set_ne env _ (hPadNe2 (inputSymForUse oc.ctx.ap ps) pb rfl rfl)]
            exact hPadLk0)
      have hEqS0 : (implementCopiesAux (copyEdgeS0 oc copyOp o sinp padSym?) nxt).1 =
          (lowerCopyStmt copyOp
            (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
              then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer)
            (sinp.bounds.map fun iv => iv.min.getD (.const 0)) ⟨oc.ctx.al.nextVarId + 2⟩ o.dims
            (padSym?.map (inputSymForUse oc.ctx.ap)) nxt).1 := by
        unfold copyEdgeS0; dsimp only; simp only [hOS, ↓reduceIte, implementCopiesAux]
      exact stepPostInv_setRunning hTidLt (hEqS0 ▸ ExecStmtSpec.lowerCopy cm hTag (.start hSpec))
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | false =>
    simp only [hOS, Bool.false_eq_true, ↓reduceIte] at hNxt hEnv hAt
    have hSlAllNone : sinp.outputSlice.all Option.isNone = true := List.all_eq_true.mpr fun s? hs? => by
      cases s? with
      | none => rfl
      | some e =>
        have hA : sinp.outputSlice.any Option.isSome = true := List.any_eq_true.mpr ⟨some e, hs?, rfl⟩
        rw [hOS] at hA; cases hA
    have hEvSlSan := evalOptIntExprList_of_all_none (fnEnv := oc.ctx.opEnv.exprFns) (td := fun _ => false)
      (env := oc.ctx.sanEnv) (st := {}) hSlAllNone
    let cm := copyEdgeMeta_of_atOutSlice (origEnv := env) (origPadBuf? := origPadBuf?) (dstFinal := dstAC)
      hsf hComp hk ho hInp hNotElim (by cases isPadded <;> cases origPadBuf? <;> exact hPadInv) hEnv.hSc
      hEnv.hRootCrops hEnv.hOwnedRaw
      (fun _ _ => rfl)
      (fun e he v hvM => by
        have h1 := hBoundsM e he v hvM; unfold copyEdgeS1 at h1; dsimp only at h1; simp only [hOS, Bool.false_eq_true, ↓reduceIte] at h1; exact h1)
      hSrcView hSrcInCrop hDstCur hEvOC hDstAC hEvSlSan (by simp [hOS])
    have hNxtS0 : stmtMaxVarId (.copyStmt copyOp
        (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sinp.bounds.map fun iv => iv.min.getD (.const 0))
        (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer)
        o.dims (padSym?.map (inputSymForUse oc.ctx.ap))) < nxt := by
      unfold copyEdgeS0 at hNxt; dsimp only at hNxt; simp only [hOS, Bool.false_eq_true, ↓reduceIte] at hNxt; exact hNxt
    have hSpec := loweredCopySpec_init (padBuf? := origPadBuf?) hNxtS0 hLkSrc hLkDstAC (by
      cases padSym? with
      | none => cases origPadBuf? <;> [trivial; exact False.elim hPadLk0]
      | some ps => cases origPadBuf? <;> [exact False.elim hPadLk0; exact hPadLk0])
    have hEqS0 : (implementCopiesAux (copyEdgeS0 oc copyOp o sinp padSym?) nxt).1 =
        (lowerCopyStmt copyOp
          (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
            then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sinp.bounds.map fun iv => iv.min.getD (.const 0))
          (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer)
          o.dims (padSym?.map (inputSymForUse oc.ctx.ap)) nxt).1 := by
      unfold copyEdgeS0; dsimp only; simp only [hOS, Bool.false_eq_true, ↓reduceIte, implementCopiesAux]
    rw [hEqS0] at hAt
    exact step_lowerCopy cm hTag hTagPh (.start hSpec) hTid1 hCM hAt hStep

private theorem step_copyEdge_atOutCrop {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {loc : LocalAllocMap} {sf : SanitizedFunc} {copyOp : Option CopyOpId} {isPadded : Bool}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {idx : Nat} {padSym? : Option Var}
    {srcBuf : BufferVal} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hk : sf.orig.kind = .copy copyOp isPadded) (ho : sf.orig.outputs = [o])
    (hInp : sf.inputs[idx]? = some sinp)
    (hNotElim : isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧ padSym? = none)
    (hPad : isPadded = true → idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ padSym? = some padInp.orig.buffer)
    (hTag : StageTagFuncOk oc rCur tag? sf.orig.id)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hLkSrc : env.lookupBuf (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
        then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) = some srcBuf)
    (hSrcView : OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer srcBuf)
    (hSrcInCrop : IsMutableRoot oc.ctx sinp.orig.buffer →
      !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true →
      ∀ cSrc, srcBuf.ContainsCoord cSrc →
        ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
          MathBuf.CoordInOptBox inCropBox cSrc)
    (hNxt : stmtMaxVarId (copyEdgeS2 oc copyOp o sinp padSym?) < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] []
      (stmtMentionsVar · (copyEdgeS2 oc copyOp o sinp padSym?)))
    (hTid1 : 1 ≤ tid.id) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux (copyEdgeS2 oc copyOp o sinp padSym?) nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hSfP := oc.ctx.ha.sanFuncs_props sf hsf
  have hIdxLt : idx < sf.orig.inputs.length := by
    have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps idx sinp sf.orig.inputs[idx] hInp (List.getElem?_eq_getElem hIdxLt)
  have hDeclO := isDeclaredBuf_of_funcOutput (o := o) hsf hComp (by simp [ho])
  unfold copyEdgeS2 at hNxt hEnv hAt; dsimp only at hNxt hEnv hAt
  cases hOC : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) with
  | true =>
    simp only [hOC, ↓reduceIte] at hNxt hEnv hAt
    simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_cropBuffer _ _ _ _ _ _ _ _ dstBuf0 evalBounds sh₁ hA hLk hEvBnd =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      obtain ⟨b0, hLk0, hDstCur⟩ := hEnv.hBuf.hCur o.buffer hDeclO (by simp [stmtMentionsVar])
      rw [hLk, Option.some.injEq] at hLk0; subst b0
      have hOCSafeR : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur) sinp.outputCrop := fun iv hiv =>
        let h := hInpP.outputCrop_safe iv hiv
        ⟨fun e he => exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
            (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))) (h.1 e he),
         fun e he => exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
            (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))) (h.2 e he)⟩
      obtain ⟨_, hEvRaw⟩ := hEnv.hSc.evalOptIntervalList_to_raw hOCSafeR (fun v hv => by simp [stmtMentionsVar, hv]) hEvBnd
      have hEvSan : evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.outputCrop = .ok evalBounds :=
        (evalPureBox_agreeOn_scope hInpP.outputCrop_safe hEnv.hSc.hAg0).symm.trans hEvRaw
      have hFr1 := copyEdgeTmp_fresh (ctx := oc.ctx) (rCur := rCur) (k := 1) (by omega)
      have hSrcNe1 : (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) ≠ ⟨oc.ctx.al.nextVarId + 1⟩ := by
        split
        · intro h; have := congrArg Var.id h; dsimp at this; omega
        · exact (hFr1.2.2 sinp.orig.buffer (isDeclaredBuf_of_funcInput hsf hComp (hInpP.orig_eq ▸ List.getElem_mem hIdxLt))).2.1
      have hSub1 : ∀ v, stmtMentionsVar v (copyEdgeS1 oc copyOp o sinp padSym?) = true →
          stmtMentionsVar v (.cropBuffer ⟨oc.ctx.al.nextVarId + 1⟩ o.buffer sinp.outputCrop (copyEdgeS1 oc copyOp o sinp padSym?)) = true :=
        fun v hv => by simp [stmtMentionsVar, hv]
      have hEnv1 : ScopeEnvInv oc envRawRoot rCur fuel
          (env.set ⟨oc.ctx.al.nextVarId + 1⟩ (.buf (dstBuf0.cropBuffer evalBounds))) envRaw
          (killLoc ⟨oc.ctx.al.nextVarId + 1⟩ loc) [] [] [] (stmtMentionsVar · (copyEdgeS1 oc copyOp o sinp padSym?)) :=
        { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
          hSc := (hEnv.hSc.set_env_disj _ hFr1.1 hFr1.2.1).mono hSub1
          hBuf := (hEnv.hBuf.set_fresh _ hFr1.2.2).mono hSub1
          hLoc := localLocPairOk_kill_env hEnv.hLoc _ _
          hRootCrops := hEnv.hRootCrops
          hOwnedRaw := hEnv.hOwnedRaw }
      exact stepPostInv_setRunning hTidLt
        (.copyEdge hsf hComp hk ho hInp hNotElim hPad hTag
          (.atOutSlice srcBuf dstBuf0 (dstBuf0.cropBuffer evalBounds) evalBounds
            (by rw [Env.lookupBuf, Env.set_ne env _ hSrcNe1]; exact hLkSrc) hSrcView hSrcInCrop hDstCur
            (by simp only [hOC, ↓reduceIte, Env.lookupBuf, Env.set_same, Option.bind_some, RuntimeVal.asBuf?])
            hEvSan (by simp [hOC]))
          (by simp only [stmtMaxVarId] at hNxt; omega) hEnv1)
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | false =>
    simp only [hOC, Bool.false_eq_true, ↓reduceIte] at hNxt hEnv hAt
    have hMentO : stmtMentionsVar o.buffer (copyEdgeS1 oc copyOp o sinp padSym?) = true := by
      unfold copyEdgeS1 copyEdgeS0; simp only [hOC, Bool.false_eq_true, ↓reduceIte]
      split <;> simp [stmtMentionsVar]
    obtain ⟨dstBuf0, hLkO, hDstCur⟩ := hEnv.hBuf.hCur o.buffer hDeclO hMentO
    obtain ⟨hEvSan, hAllIn⟩ := evalPureBox_of_noCrop (fnEnv := oc.ctx.opEnv.exprFns) (ρ := oc.ctx.sanEnv) hOC
    exact step_copyEdge_atOutSlice (dstAC := dstBuf0) hsf hComp hk ho hInp hNotElim hPad hTag hTagPh hLkSrc hSrcView hSrcInCrop
      hDstCur (by simp only [hOC, Bool.false_eq_true, ↓reduceIte]; exact hLkO) hEvSan
      (by simp only [hOC, Bool.false_eq_true, ↓reduceIte]; exact ⟨trivial, hAllIn⟩)
      hNxt hEnv hTid1 hCM hAt hStep

/-- Step helper for `ExecStmtSpec.copyEdge` (`atInCrop`, `atOutCrop`, `atOutSlice`). -/
theorem step_copyEdge {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {loc : LocalAllocMap} {sf : SanitizedFunc} {copyOp : Option CopyOpId} {isPadded : Bool}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {idx : Nat} {padSym? : Option Var}
    {rawS : Stmt} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hk : sf.orig.kind = .copy copyOp isPadded) (ho : sf.orig.outputs = [o])
    (hInp : sf.inputs[idx]? = some sinp)
    (hNotElim : isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧ padSym? = none)
    (hPad : isPadded = true → idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ padSym? = some padInp.orig.buffer)
    (hTag : StageTagFuncOk oc rCur tag? sf.orig.id)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hPhase : CopyEdgePhase oc rCur env envRaw sf copyOp isPadded o sinp idx padSym? rawS)
    (hNxt : stmtMaxVarId rawS < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · rawS))
    (hTid1 : 1 ≤ tid.id) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux rawS nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hSfP := oc.ctx.ha.sanFuncs_props sf hsf
  have hIdxLt : idx < sf.orig.inputs.length := by
    have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps idx sinp sf.orig.inputs[idx] hInp (List.getElem?_eq_getElem hIdxLt)
  cases hPhase with
  | atInCrop =>
    have hDeclS := isDeclaredBuf_of_funcInput hsf hComp (hInpP.orig_eq ▸ List.getElem_mem hIdxLt)
    have hEqEmit : emitCopyEdge oc.ctx.al copyOp o sinp padSym? =
        if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
        then .cropBuffer ⟨oc.ctx.al.nextVarId⟩ (inputSymForUse oc.ctx.ap sinp.orig.buffer) sinp.inputCrop
          (copyEdgeS2 oc copyOp o sinp padSym?)
        else copyEdgeS2 oc copyOp o sinp padSym? := by
      unfold emitCopyEdge copyEdgeS2 copyEdgeS1 copyEdgeS0
      simp only [oc.ctx.ha.spec_eq]
    rw [hEqEmit] at hNxt hEnv hAt
    cases hIC : !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig with
    | true =>
      simp only [hIC, ↓reduceIte] at hNxt hEnv hAt
      simp only [implementCopiesAux] at hAt
      cases hStep with
      | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf0 evalBounds sh₁ hA hLk hEvBnd =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        obtain ⟨b0, hLk0, hSrcIn0⟩ := hEnv.hBuf.hInUse sinp.orig.buffer hDeclS (by simp [stmtMentionsVar])
        rw [hLk, Option.some.injEq] at hLk0; subst b0
        have hv := oc.ctx.ha.resolved_valid
        have hICSafeR : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur) sinp.inputCrop := fun iv hiv =>
          let h := hInpP.inputCrop_safe iv hiv
          ⟨fun e he => exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
              (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))) (h.1 e he),
           fun e he => exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
              (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))) (h.2 e he)⟩
        obtain ⟨_, hEvICRaw⟩ := hEnv.hSc.evalOptIntervalList_to_raw hICSafeR (fun v hvM => by simp [stmtMentionsVar, hvM]) hEvBnd
        have hEvICSan : evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok evalBounds :=
          (evalPureBox_agreeOn_scope hInpP.inputCrop_safe hEnv.hSc.hAg0).symm.trans hEvICRaw
        have hSrcInCrop : IsMutableRoot oc.ctx sinp.orig.buffer →
            !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true →
            ∀ cSrc, (srcBuf0.cropBuffer evalBounds).ContainsCoord cSrc →
              ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
                MathBuf.CoordInOptBox inCropBox cSrc := fun hMutS _ cSrc hcSrc => by
          obtain ⟨hNbS, hRkSFn⟩ := hSrcIn0.hMutMeta hMutS
          obtain ⟨sb, hfbs, _, _, _, hICLen0, _⟩ := hv.funcs_inputs_valid sf.orig hSfP.orig_mem sf.orig.inputs[idx] (List.getElem_mem hIdxLt)
          have hsbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp (hInpP.orig_eq.symm ▸ hfbs)
          obtain ⟨nsb, hfnS, hNsbV⟩ := oc.ctx.ha.nodes_complete sb hsbM.1
          have hRkS : srcBuf0.rank = sb.dims.length := by rw [← hNsbV.expr_eq]; exact hRkSFn nsb (hsbM.2 ▸ hfnS)
          have hICLen : evalBounds.length ≤ srcBuf0.rank := by
            rw [(evalPureBox_eq_ok_iff.mp hEvICSan).1, hInpP.inputCrop_len, hRkS]; exact hICLen0
          obtain ⟨hContS, _⟩ := cropBuffer_containsCoord_and_backing hICLen fun d _ _ hgd _ => by
            have hd : d < srcBuf0.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hICLen; omega
            unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hNbS _ (List.getElem_mem hd)
          exact ⟨evalBounds, hEvICSan, ((hContS cSrc).mp hcSrc).2⟩
        have hFr0 := copyEdgeTmp_fresh (ctx := oc.ctx) (rCur := rCur) (k := 0) (by omega)
        have hSub1 : ∀ v, stmtMentionsVar v (copyEdgeS2 oc copyOp o sinp padSym?) = true →
            stmtMentionsVar v (.cropBuffer ⟨oc.ctx.al.nextVarId⟩ (inputSymForUse oc.ctx.ap sinp.orig.buffer)
              sinp.inputCrop (copyEdgeS2 oc copyOp o sinp padSym?)) = true :=
          fun v hv => by simp [stmtMentionsVar, hv]
        have hEnv1 : ScopeEnvInv oc envRawRoot rCur fuel
            (env.set ⟨oc.ctx.al.nextVarId⟩ (.buf (srcBuf0.cropBuffer evalBounds))) envRaw
            (killLoc ⟨oc.ctx.al.nextVarId⟩ loc) [] [] [] (stmtMentionsVar · (copyEdgeS2 oc copyOp o sinp padSym?)) :=
          { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
            hSc := (hEnv.hSc.set_env_disj _ (by simpa using hFr0.1) (by simpa using hFr0.2.1)).mono hSub1
            hBuf := (hEnv.hBuf.set_fresh _ (by simpa using hFr0.2.2)).mono hSub1
            hLoc := localLocPairOk_kill_env hEnv.hLoc _ _
            hRootCrops := hEnv.hRootCrops
            hOwnedRaw := hEnv.hOwnedRaw }
        exact stepPostInv_setRunning hTidLt
          (.copyEdge hsf hComp hk ho hInp hNotElim hPad hTag
            (.atOutCrop (srcBuf0.cropBuffer evalBounds)
              (by simp only [hIC, ↓reduceIte, Env.lookupBuf, Env.set_same, Option.bind_some, RuntimeVal.asBuf?])
              (outerBufView_of_cropBuffer hSrcIn0.hOuterView evalBounds) hSrcInCrop)
            (by simp only [stmtMaxVarId] at hNxt; omega) hEnv1)
          (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
      | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
    | false =>
      simp only [hIC, Bool.false_eq_true, ↓reduceIte] at hNxt hEnv hAt
      have hMentS : stmtMentionsVar (inputSymForUse oc.ctx.ap sinp.orig.buffer) (copyEdgeS2 oc copyOp o sinp padSym?) = true := by
        unfold copyEdgeS2 copyEdgeS1 copyEdgeS0; simp only [hIC, Bool.false_eq_true, ↓reduceIte]
        split <;> split <;> simp [stmtMentionsVar]
      obtain ⟨srcBuf0, hLkS, hSrcIn0⟩ := hEnv.hBuf.hInUse sinp.orig.buffer hDeclS hMentS
      exact step_copyEdge_atOutCrop hsf hComp hk ho hInp hNotElim hPad hTag hTagPh
        (by simp only [hIC, Bool.false_eq_true, ↓reduceIte]; exact hLkS) hSrcIn0.hOuterView
        (fun _ h => by simp at hIC; simp [hIC] at h) hNxt hEnv hTid1 hCM hAt hStep
  | atOutCrop srcBuf hLkSrc hSrcView hSrcInCrop =>
    exact step_copyEdge_atOutCrop hsf hComp hk ho hInp hNotElim hPad hTag hTagPh hLkSrc hSrcView hSrcInCrop hNxt hEnv hTid1 hCM hAt hStep
  | atOutSlice srcBuf dstBuf0 dstAC outCropBox hLkSrc hSrcView hSrcInCrop hDstCur hLkDstAC hEvOC hDstAC =>
    exact step_copyEdge_atOutSlice hsf hComp hk ho hInp hNotElim hPad hTag hTagPh hLkSrc hSrcView hSrcInCrop hDstCur hLkDstAC hEvOC hDstAC hNxt hEnv hTid1 hCM hAt hStep

end Slinky.Builder
