/-
Per-phase `NoFailStep` preservation helpers for Stage-3b alias declarations
(`step_ownedDecls_alias`, `step_ownedDecls`, and `step_declMid`).
-/

module

public import Slinky.Builder.Concurrency.OracleStepDecl

@[expose] public section

namespace Slinky.Builder

private abbrev TopPipeDeclInv (oc : OracleLoopCtx) (rCur : LoopRef) (fuel : Nat)
    (sa : ScopeAnalysis) (sfi : ScopeFoldInfo) (tag? : Option (StageTag oc))
    (env : Env) (s1 rawS : Stmt) (nxt : Nat) : Prop :=
  rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
  ∃ ps, oc.pipe? = some ps ∧
    env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
    (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
    s1 = rawS

private theorem isMutableRoot_edge_iff {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf) :
    IsMutableRoot ctx c ↔ IsMutableRoot ctx p := by
  have hR := (ctx.hal.acyclic c p tr hEdge).2
  simp only [IsMutableRoot, hR]

/-- Helper: build `CurBufProps` from `OuterBackingProps` + raw-domain containment for an owned alias child. -/
private theorem curBufProps_of_aliasBack {oc : OracleLoopCtx} {rCur : LoopRef} {envRaw : Env}
    {n : BufferNode} {curBuf : BufferVal}
    (hrCur : rCur < oc.ctx.spec.loops.size) (hNMem : n ∈ oc.ctx.ap.nodes)
    (hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur)
    (hBack : OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym curBuf)
    (hDom : IsMutableRoot oc.ctx n.sym →
      ∃ rawBox eRaw, oc.ctx.fp.rawBoundsAt rCur n.sym = some rawBox ∧
        evalPureBox oc.ctx.opEnv.exprFns envRaw rawBox = .ok eRaw ∧
        ∀ c : Coord, curBuf.ContainsCoord c → MathBuf.CoordInOptBox eRaw c) :
    CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym curBuf :=
  curBufProps_of_owned hrCur hNMem hStEq hBack.hOuterView hBack.hCM hBack.hMutMeta hDom

private theorem notMut_of_noCrop_true_decl {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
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

private theorem evalOptIntExprList_to_sliceMapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {xs : List (Option Expr)} {vals : List (Option Int)},
      isPureExprOptList xs = true →
      evalOptIntExprList fnEnv (fun _ => false) ρ {} xs = .ok (vals, {}) →
      (xs.mapM fun s? => match s? with
        | none => (.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some) = .ok vals
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by simp [evalOptIntExprList] at h
  | none :: rest, vals, hp, h => by
    simp only [isPureExprOptList] at hp
    simp only [evalOptIntExprList, bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨vs, st1⟩, hRest, rfl, rfl⟩ := h
    have hRec := evalOptIntExprList_to_sliceMapM hp hRest
    simp [List.mapM_cons, hRec, bind, Except.bind, pure, Except.pure]
  | some e :: rest, vals, hp, h => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalOptIntExprList, bind_except_eq_ok] at h
    obtain ⟨⟨rv, st1⟩, hE, hRest⟩ := h
    cases rv with
    | int v =>
      simp only [bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq] at hRest
      obtain ⟨⟨vs, st2⟩, hR, rfl, rfl⟩ := hRest
      obtain ⟨hEvP, rfl⟩ := (evalExpr_of_pure_ok_iff hp.1).mp hE
      have hEvInt : evalPureInt fnEnv ρ e = .ok v := by unfold evalPureInt; rw [hEvP]; rfl
      have hRec := evalOptIntExprList_to_sliceMapM hp.2 hR
      rw [List.mapM_cons, hRec]
      simp only [hEvInt, Except.map, bind, Except.bind, pure, Except.pure]
    | buf _ | ptr _ | task _ => simp at hRest

private theorem sharedSym_none_of_parentSome {ctx : SimCtx} {v p : Var} {tr : AliasTransform}
    (hPar : ctx.al.forest.parentOf? v = some (p, tr)) : ctx.al.forest.sharedSym? v = none := by
  cases hSh : ctx.al.forest.sharedSym? v with
  | none => rfl
  | some _ =>
    have hG := (ctx.hal.sharedSyms_complete v).mpr (by simp [hSh])
    obtain ⟨_, _, _, hGV⟩ := ctx.hal.grown_valid v hG
    have hUn := hGV.unaliased
    rw [hPar] at hUn; cases hUn

private theorem mem_of_exprMentionsVarOptList {v : Var} :
    ∀ {xs : List (Option Expr)}, exprMentionsVarOptList v xs = true →
      ∃ e, some e ∈ xs ∧ exprMentionsVar v e = true
  | [], h => by simp [exprMentionsVarOptList] at h
  | none :: rest, h => by
    obtain ⟨e, he, hm⟩ := mem_of_exprMentionsVarOptList (xs := rest) h
    exact ⟨e, List.mem_cons_of_mem _ he, hm⟩
  | some e :: rest, h => by
    simp only [exprMentionsVarOptList, Bool.or_eq_true] at h
    rcases h with h1 | h2
    · exact ⟨e, List.mem_cons_self, h1⟩
    · obtain ⟨e', he', hm'⟩ := mem_of_exprMentionsVarOptList (xs := rest) h2
      exact ⟨e', List.mem_cons_of_mem _ he', hm'⟩

private theorem mem_fst_of_mem_zipIdx {α : Type} {xs : List α} {x : α} {d : Nat}
    (h : (x, d) ∈ xs.zipIdx) : x ∈ xs := by
  obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem h
  have hi' : i < xs.length := by simpa using hi
  rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi
  exact hgi.1 ▸ List.getElem_mem hi'

private theorem isPureExprOptList_of_safe {P : Var → Prop} :
    ∀ {xs : List (Option Expr)}, (∀ e, some e ∈ xs → ExprSafe P e) → isPureExprOptList xs = true
  | [], _ => rfl
  | none :: rest, h => isPureExprOptList_of_safe (xs := rest) fun e he => h e (List.mem_cons_of_mem _ he)
  | some e :: rest, h => by
    simp only [isPureExprOptList, Bool.and_eq_true]
    exact ⟨(h e List.mem_cons_self).1, isPureExprOptList_of_safe (xs := rest) fun e' he' => h e' (List.mem_cons_of_mem _ he')⟩

/-! ### Section 1: Shifted-`makeBuffer` Alias Declarations -/

/-- Pure evaluation of `atCoords` and `mbDims` for a `.shiftedMakeBuffer` alias declaration. -/
private theorem shifted_eval_raw {oc : OracleLoopCtx} {envRawRoot env envRaw : Env} {rCur : LoopRef}
    {n : BufferNode} {offs : List Expr} {inh : List Bool}
    {rawBox : BoxExpr} {atVals : List (Option Int)} {rawDims : List DimVal}
    {isDone : TaskId → Bool} {sh₁ sh₂ sh₃ : RuntimeState} {M : Var → Bool}
    (hRawSafe : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur) rawBox)
    (hOffSafe : ∀ (d : Nat) (_ : d < offs.length), ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) offs[d])
    (hSc : ScopeScalarEnvOk oc.ctx oc.φ oc.rRoot envRawRoot rCur env envRaw M)
    (hAtM : ∀ v, exprMentionsVarOptList v ((rawBox.zipIdx).map fun (iv, d) =>
      if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))) = true → M v = true)
    (hMbM : ∀ v, ((rawBox.zipIdx).map fun (iv, d) =>
      ({ bounds := iv, stride := none,
         foldFactor := if inh.getD d false then (oc.ctx.al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) else none } : DimExpr)).any (dimExprMentionsVar v) = true → M v = true)
    (hEvAt : evalOptIntExprList oc.ctx.opEnv.exprFns isDone env sh₁
      ((rawBox.zipIdx).map fun (iv, d) =>
        if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))) = .ok (atVals, sh₂))
    (hEvD : evalDimExprs oc.ctx.opEnv.exprFns isDone env sh₂
      ((rawBox.zipIdx).map fun (iv, d) =>
        { bounds := iv, stride := none,
          foldFactor := if inh.getD d false then (oc.ctx.al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) else none })
      1 DimVal.unfolded = .ok (rawDims, sh₃)) :
    ((((rawBox.zipIdx).map fun (iv, d) =>
        if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))).mapM
      fun s? => match s? with
        | none => (.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt oc.ctx.opEnv.exprFns envRaw e).map some) = .ok atVals) ∧
    evalDimExprs oc.ctx.opEnv.exprFns (fun _ => false) envRaw {}
      ((rawBox.zipIdx).map fun (iv, d) =>
        { bounds := iv, stride := none,
          foldFactor := (if inh.getD d false then (oc.ctx.al.effectiveDimFoldAt n.sym d).map (·.factor) else none).map Expr.const })
      1 DimVal.unfolded = .ok (rawDims, {}) := by
  let atCoords : List (Option Expr) := (rawBox.zipIdx).map fun (iv, d) =>
    if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))
  let mbDims : List DimExpr := (rawBox.zipIdx).map fun (iv, d) =>
    { bounds := iv, stride := none,
      foldFactor := if inh.getD d false then (oc.ctx.al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) else none }
  have hAtSafe : ∀ e, some e ∈ atCoords → ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) e := fun e he => by
    obtain ⟨⟨iv, d⟩, hZip, hEq⟩ := List.mem_map.mp he
    cases hInh : inh.getD d false with
    | true => simp only [hInh, ↓reduceIte] at hEq; cases hEq
    | false =>
      simp only [hInh, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hEq; subst e
      have hI := hRawSafe iv (mem_fst_of_mem_zipIdx hZip)
      have hLoS : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (iv.min.getD (.const 0)) := by
        cases hm : iv.min with | none => exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩ | some e0 => exact hI.1 e0 hm
      have hOffS : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (offs.getD d (.const 0)) := by
        rw [List.getD_eq_getElem?_getD]
        by_cases hd : d < offs.length
        · rw [List.getElem?_eq_getElem hd]; exact hOffSafe d hd
        · rw [List.getElem?_eq_none (by omega)]; exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
      unfold simpAddOff; split
      · exact hOffS
      · split
        · exact hLoS
        · exact ⟨by simp only [Expr.add, isPureExpr, Bool.and_eq_true]; exact ⟨hLoS.1, hOffS.1⟩,
            by simp only [Expr.add, exprHasNoBufField, Bool.and_eq_true]; exact ⟨hLoS.2.1, hOffS.2.1⟩,
            fun v hv => by simp only [Expr.add, exprMentionsVar, Bool.or_eq_true] at hv; exact hv.elim (hLoS.2.2 v) (hOffS.2.2 v)⟩
  have hAtPure : isPureExprOptList atCoords = true := isPureExprOptList_of_safe hAtSafe
  obtain ⟨_, hEvAtRaw⟩ := evalOptIntExprList_of_valRelOpt hAtPure
    (fun v hvM => let ⟨e, he, hm⟩ := mem_of_exprMentionsVarOptList hvM; hSc.hValAg v (hAtM v hvM) ((hAtSafe e he).2.2 v hm)) hEvAt
  have hMbPure : mbDims.all isPureDimExpr = true := List.all_eq_true.mpr fun de hde => by
    obtain ⟨⟨iv, d⟩, hZip, rfl⟩ := List.mem_map.mp hde
    have hI := hRawSafe iv (mem_fst_of_mem_zipIdx hZip)
    simp only [isPureDimExpr, isPureIntervalExpr, Bool.and_eq_true]
    refine ⟨⟨⟨by cases h : iv.min with | none => rfl | some e => exact (hI.1 e h).1,
              by cases h : iv.max with | none => rfl | some e => exact (hI.2 e h).1⟩, rfl⟩, ?_⟩
    cases hInh : inh.getD d false with
    | true => simp only [↓reduceIte]; cases oc.ctx.al.effectiveDimFoldAt n.sym d <;> rfl
    | false => rfl
  have hMbOk : ∀ v, mbDims.any (dimExprMentionsVar v) = true → OkVarAtFoldScope oc.ctx.fp rCur v := fun v hvM => by
    obtain ⟨de, hde, hM⟩ := List.any_eq_true.mp hvM
    obtain ⟨⟨iv, d⟩, hZip, rfl⟩ := List.mem_map.mp hde
    have hI := hRawSafe iv (mem_fst_of_mem_zipIdx hZip)
    rcases iv with ⟨lo?, hi?⟩
    unfold dimExprMentionsVar at hM; dsimp only at hM
    cases hInh : inh.getD d false <;> simp only [hInh, ↓reduceIte, Bool.false_eq_true] at hM
    · simp only [Bool.or_false, intervalMentionsVar, Bool.or_eq_true] at hM
      rcases hM with h1 | h2
      · cases lo? with | none => simp at h1 | some e => exact (hI.1 e rfl).2.2 v (by simpa using h1)
      · cases hi? with | none => simp at h2 | some e => exact (hI.2 e rfl).2.2 v (by simpa using h2)
    · cases hF : oc.ctx.al.effectiveDimFoldAt n.sym d <;>
        simp only [hF, Option.map_none, Option.map_some, exprMentionsVar, Bool.or_false, intervalMentionsVar, Bool.or_eq_true] at hM <;>
        rcases hM with h1 | h2
      · cases lo? with | none => simp at h1 | some e => exact (hI.1 e rfl).2.2 v (by simpa using h1)
      · cases hi? with | none => simp at h2 | some e => exact (hI.2 e rfl).2.2 v (by simpa using h2)
      · cases lo? with | none => simp at h1 | some e => exact (hI.1 e rfl).2.2 v (by simpa using h1)
      · cases hi? with | none => simp at h2 | some e => exact (hI.2 e rfl).2.2 v (by simpa using h2)
  obtain ⟨_, hEvDRaw⟩ := evalDimExprs_of_valRelOpt hMbPure
    (fun v hvM => hSc.hValAg v (hMbM v hvM) (hMbOk v hvM)) hEvD
  have hEqL : ((rawBox.zipIdx).map fun (iv, d) =>
      { bounds := iv, stride := none,
        foldFactor := (if inh.getD d false then (oc.ctx.al.effectiveDimFoldAt n.sym d).map (·.factor) else none).map Expr.const }) = mbDims :=
    List.map_congr_left fun ⟨iv, d⟩ _ => by
      cases hInh : inh.getD d false with
      | true => simp only [hInh, ↓reduceIte, Option.map_map]; rfl
      | false => simp only [hInh, Bool.false_eq_true, ↓reduceIte, Option.map_none]
  exact ⟨evalOptIntExprList_to_sliceMapM hAtPure hEvAtRaw, hEqL ▸ hEvDRaw⟩

/-- Extract `offVals` (evaluating `tr.offsets` in `ctx.sanEnv`) and relate `atVals` to `rawDims.min + offVals`. -/
private theorem shifted_extract_offVals {oc : OracleLoopCtx} {rCur : LoopRef} {envRaw : Env}
    {n pa : BufferNode} {p : Var} {tr : AliasTransform} {sf : SanitizedFunc} {sinp : SanitizedFuncInput}
    {o : FuncOutput} {offs : List Expr} {inh : List Bool}
    {rawBox : BoxExpr} {eRaw : List (Option Int × Option Int)}
    {rawDims : List DimVal} {atVals : List (Option Int)}
    (ep : AliasEdgeProps oc.ctx.spec oc.ctx.fp oc.ctx.al.forest n.sym p tr n pa sf sinp o)
    (hEkV : AliasEdgeShiftedValid oc.ctx.fp oc.ctx.al.forest p tr n pa offs inh)
    (hAg0 : ∀ v, OkVarAtScope oc.ctx.spec oc.ctx.ap.resolved oc.ctx.ap.sanitizer 0 v → envRaw v = oc.ctx.sanEnv v)
    (hRawLen : rawBox.length = n.expr.dims.length)
    (hRawSafe : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur) rawBox)
    (hEvRaw : evalPureBox oc.ctx.opEnv.exprFns envRaw rawBox = .ok eRaw)
    (hRawDLen : rawDims.length = rawBox.length)
    (hDimBox : ∀ (i : Nat) (dv : DimVal) (oi : Option Int × Option Int),
      rawDims[i]? = some dv → eRaw[i]? = some oi → oi = (some dv.min, some dv.max))
    (hAtMapM : (((rawBox.zipIdx).map fun (iv, d) =>
        if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))).mapM
      fun s? => match s? with
        | none => (.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt oc.ctx.opEnv.exprFns envRaw e).map some) = .ok atVals) :
    atVals.length = rawBox.length ∧
    ∃ offVals : List Int,
      tr.offsets.mapM (evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv) = .ok offVals ∧
      ∀ (d : Nat) (dv : DimVal), rawDims[d]? = some dv →
        (inh.getD d false = true → atVals[d]? = some none) ∧
        (inh.getD d false = false → atVals[d]? = some (some (dv.min + offVals.getD d 0))) := by
  obtain ⟨hAtLen0, hAtGet⟩ := list_mapM_except_ok_iff.mp hAtMapM
  have hAtLen : atVals.length = rawBox.length := by simpa using hAtLen0
  have hOffLen : tr.offsets.length = rawBox.length := by rw [ep.offsets_len, hRawLen]
  have hEachOff : ∀ d (hd : d < rawBox.length), ∃ ov : Int,
      evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv (offs.getD d (.const 0)) = .ok ov ∧
      (inh.getD d false = true → atVals[d]? = some none) ∧
      (inh.getD d false = false → ∀ dv, rawDims[d]? = some dv → atVals[d]? = some (some (dv.min + ov))) := by
    intro d hd
    have hAtD := hAtGet d
      (if inh.getD d false then none else some (simpAddOff (rawBox[d].min.getD (.const 0)) (offs.getD d (.const 0))))
      (atVals[d]'(by omega))
      (by simp [hd])
      (List.getElem?_eq_getElem (by omega))
    cases hInh : inh.getD d false with
    | true =>
      rw [hInh] at hAtD; simp only [↓reduceIte, Except.ok.injEq] at hAtD
      have hCz := hEkV.inh_zero_off d (by omega) hInh
      exact ⟨0, isConstZero_evalPureInt hCz, fun _ => by rw [List.getElem?_eq_getElem (by omega), ← hAtD], fun h => by cases h⟩
    | false =>
      rw [hInh] at hAtD; simp only [Bool.false_eq_true, ↓reduceIte] at hAtD
      cases hEvSum : evalPureInt oc.ctx.opEnv.exprFns envRaw (simpAddOff (rawBox[d].min.getD (.const 0)) (offs.getD d (.const 0))) with
      | error _ => rw [hEvSum] at hAtD; cases hAtD
      | ok sumV =>
        simp only [hEvSum, Except.map, Except.ok.injEq] at hAtD
        have hRdLt : d < rawDims.length := by omega
        have hEdLt : d < eRaw.length := by have := (evalPureBox_eq_ok_iff.mp hEvRaw).1; omega
        have hOiEq := hDimBox d rawDims[d] eRaw[d] (List.getElem?_eq_getElem hRdLt) (List.getElem?_eq_getElem hEdLt)
        obtain ⟨oi', hOi', hEvIv⟩ := (evalPureBox_getElem?_ok hEvRaw).2 d rawBox[d] (List.getElem?_eq_getElem hd)
        rw [List.getElem?_eq_getElem hEdLt, Option.some.injEq] at hOi'; subst oi'
        rw [hOiEq, evalPureInterval_iff] at hEvIv
        have hLoEv : evalPureInt oc.ctx.opEnv.exprFns envRaw (rawBox[d].min.getD (.const 0)) = .ok rawDims[d].min := by
          cases hm : rawBox[d].min with | none => simp [hm, OptEndpointEval] at hEvIv | some e => simpa [hm, OptEndpointEval] using hEvIv.1
        have hLoP : isPureExpr (rawBox[d].min.getD (.const 0)) = true := by
          cases hm : rawBox[d].min with | none => rfl | some e => exact ((hRawSafe rawBox[d] (List.getElem_mem hd)).1 e hm).1
        obtain ⟨ov, hEvOffRaw, hSumEq⟩ := simpAddOff_inv_pure hLoP hLoEv hEvSum
        have hOffS0 : ExprSafe (OkVarAtScope oc.ctx.spec oc.ctx.ap.resolved oc.ctx.ap.sanitizer 0) (offs.getD d (.const 0)) := by
          rw [List.getD_eq_getElem?_getD]
          by_cases hdo : d < offs.length
          · rw [List.getElem?_eq_getElem hdo]; exact ep.offsets_safe _ (hEkV.offs_eq ▸ List.getElem_mem hdo)
          · rw [List.getElem?_eq_none (by omega)]; exact ⟨rfl, rfl, fun _ hm => by simp [exprMentionsVar] at hm⟩
        refine ⟨ov, (evalPureInt_agreeOn_scope hOffS0 hAg0).symm.trans hEvOffRaw, (fun h => by cases h), fun _ dv hdv => ?_⟩
        rw [List.getElem?_eq_getElem hRdLt, Option.some.injEq] at hdv; subst dv
        rw [List.getElem?_eq_getElem (by omega), ← hAtD, hSumEq]
  have hMapOff : ∀ k ≤ rawBox.length, ∃ vs : List Int,
      (tr.offsets.take k).mapM (evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv) = .ok vs ∧
      vs.length = k ∧
      ∀ d < k,
        (inh.getD d false = true → atVals[d]? = some none) ∧
        (inh.getD d false = false → ∀ dv, rawDims[d]? = some dv → atVals[d]? = some (some (dv.min + vs.getD d 0))) := by
    intro k; induction k with
    | zero => intro _; exact ⟨[], rfl, rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
    | succ k' ih =>
      intro hk
      obtain ⟨vs, hM, hL, hAll⟩ := ih (by omega)
      obtain ⟨ov, hOv, hT, hF⟩ := hEachOff k' (by omega)
      have hKOff : k' < tr.offsets.length := by omega
      have hGetOff : offs.getD k' (.const 0) = tr.offsets[k'] := by
        rw [hEkV.offs_eq, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hKOff]; rfl
      rw [hGetOff] at hOv
      refine ⟨vs ++ [ov], ?_, by simp [hL], fun d hd => ?_⟩
      · rw [List.take_succ_eq_append_getElem hKOff, List.mapM_append, hM]
        simp [List.mapM_cons, hOv, bind, Except.bind, pure, Except.pure]
      · by_cases hdk : d < k'
        · obtain ⟨h1, h2⟩ := hAll d hdk
          refine ⟨h1, fun hf dv hdv => ?_⟩
          have hGd : (vs ++ [ov]).getD d 0 = vs.getD d 0 := by
            rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_append_left (by omega)]
          rw [hGd]; exact h2 hf dv hdv
        · have hEq : d = k' := by omega
          subst hEq
          refine ⟨hT, fun hf dv hdv => ?_⟩
          have hGd : (vs ++ [ov]).getD d 0 = ov := by
            rw [List.getD_eq_getElem?_getD, List.getElem?_append_right (by omega), hL, Nat.sub_self]; rfl
          rw [hGd]; exact hF hf dv hdv
  obtain ⟨offVals, hOffM, _, hOffAll⟩ := hMapOff rawBox.length le_rfl
  rw [List.take_of_length_le (le_of_eq hOffLen)] at hOffM
  exact ⟨hAtLen, offVals, hOffM, fun d dv hdv =>
    let hd : d < rawBox.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
    let ⟨h1, h2⟩ := hOffAll d hd
    ⟨h1, fun hf => h2 hf dv hdv⟩⟩

/-- Step helper for `ExecStmtSpec.ownedDecls` when `parentOf? n.sym = some (p, tr)` and
    `tr.emitKind = .shiftedMakeBuffer offs inh`. -/
private theorem step_ownedDecls_alias_shifted {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {env envRaw : Env} {loc : LocalAllocMap}
    {n : BufferNode} {restOwned : List BufferNode} {p : Var} {tr : AliasTransform}
    {offs : List Expr} {inh : List Bool} {s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hParSome : oc.ctx.al.forest.parentOf? n.sym = some (p, tr))
    (hEdge : (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .shiftedMakeBuffer offs inh)
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur := (sortNodesByAliasDepth_perm _ _).subset (hSuf.subset List.mem_cons_self)
  have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
  obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  have hNB := findNode?_basic oc.ctx.hf hfnN
  have hNOwnSpec : n ∈ oc.ctx.ap.nodes ∧ ((((!n.isInput) = true ∧ (!n.isOutput) = true) ∧ (!n.isConstant) = true) ∧
      (oc.ctx.ap.spec.findProducer? n.sym).isSome = true) ∧ n.storeAt = rCur := by
    simpa [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, beq_iff_eq] using hNOwn
  have hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur := by rw [← hNB.storeAt_eq]; exact hNOwnSpec.2.2
  have hNotIn : n.expr.sym ∉ oc.ctx.spec.inputs := fun hI => by
    have hF := hNOwnSpec.2.1.1.1.1; simp [hNB.isInput_eq, hbS ▸ hI] at hF
  obtain ⟨ch, pa, _, _, _, hChF, _, _, _, _, ep⟩ := (oc.ctx.hal.edges_valid n.sym p tr hEdge).unpack
  have hChEq : ch = n := Option.some.inj (hChF.symm.trans hfnN); subst ch
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  obtain ⟨rawBox, _, hRawB, _, hRawLen, _, hRawSafe, _, hRawBndFn⟩ := oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
  have hRawBnd : isBoundedBox rawBox = true := (hRawBndFn hNotIn).1
  rw [hbS] at hRawB
  have hOrigEq : (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds = rawBox := by
    rw [hNB.storeAt_eq.trans hStEq, hRawB]; rfl
  have hDeclP := isDeclaredBuf_aliasParent hSuf hEdge
  have hHasChP : oc.ctx.al.forest.parentOf.any (fun (_, q, _) => q == p) = true :=
    List.any_eq_true.mpr ⟨(n.sym, p, tr), hEdge, by simp⟩
  have hShNone := sharedSym_none_of_parentSome hParSome
  rw [List.foldr_cons] at hSO hTopT; unfold emitBufferDecl at hSO hTopT
  simp only [hParSome, hEk, hOrigEq] at hSO hTopT
  cases hSO with
  | makeBuffer hBodySO =>
    rename_i body1; simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_makeBuffer_ok _ _ _ _ _ _ _ _ _ elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hA hEvEs hBase hEvD hBuild hVal =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      obtain ⟨bv, hEvBase, rfl⟩ := hBase
      obtain ⟨baseBuf, hLkBase, hParBack⟩ := hEnv.hBuf.hBack p hDeclP hHasChP
        (by simp [stmtMentionsVar, exprMentionsVar, Expr.bufferAt, exprMentionsVarOptList])
      unfold Expr.bufferAt evalExpr at hEvBase; dsimp only at hEvBase
      rw [hLkBase] at hEvBase; simp only [bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq] at hEvBase
      obtain ⟨⟨atVals, s2⟩, hEvAt, rfl, rfl⟩ := hEvBase
      have hOffSafe : ∀ (d : Nat) (_ : d < offs.length), ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) offs[d] := fun d hd =>
        exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
          (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0)))
          (ep.offsets_safe offs[d] (by rw [← hEkV.offs_eq]; exact List.getElem_mem hd))
      obtain ⟨hAtMapM, hEvD'⟩ := shifted_eval_raw hRawSafe hOffSafe hEnv.hSc
        (fun v hv => by simp only [stmtMentionsVar, exprMentionsVar, Expr.bufferAt, exprMentionsVarOptList, hv, Bool.or_true, Bool.true_or])
        (fun v hv => by simp only [stmtMentionsVar, hv, Bool.or_true, Bool.true_or]) hEvAt hEvD
      let foldFn : Nat → Option Int := fun d =>
        if inh.getD d false then (oc.ctx.al.effectiveDimFoldAt n.sym d).map (·.factor) else none
      have hFoldPos : ∀ d k, foldFn d = some k → 0 < k := fun d k hk => by
        dsimp only [foldFn] at hk; cases hInh : inh.getD d false with
        | true =>
          simp only [hInh, ↓reduceIte] at hk
          obtain ⟨fi, hfi, rfl⟩ := Option.map_eq_some_iff.mp hk
          exact effectiveDimFoldAt_factor_pos oc.ctx.hal hfi
        | false => simp only [hInh, Bool.false_eq_true, ↓reduceIte] at hk; cases hk
      obtain ⟨_, hDropEq, hExtNN, hAllD, eRaw, hEvRaw, hRawDLen, hDimBox, hContRaw⟩ :=
        evalDimExprs_alloc_props (boxSafe_true_of_foldScope hRawSafe) hRawBnd hFoldPos hEvD'
      obtain ⟨hAtLen, offVals, hOffM, hAtSpec⟩ :=
        shifted_extract_offVals ep hEkV hEnv.hSc.hAg0 hRawLen hRawSafe hEvRaw hRawDLen hDimBox hAtMapM
      have hElNN : elemSize ≥ 0 := by
        simp only [BufferVal.validate, Bool.and_eq_true, decide_eq_true_eq] at hVal
        unfold buildMakeBufferVal at hBuild
        cases hP : baseBuf.bufferAt atVals <;> simp only [hP, Except.ok.injEq] at hBuild <;> (rw [← hBuild] at hVal; exact hVal.1)
      have hBackBuf : OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym buf :=
        outerBackingProps_shiftedMakeBuffer hEnv.hrLt hEnv.hSc.hAncLV hEnv.hSc.hAg0 hStEq hEdge hEk
          hParBack hOffM hRawB hEvRaw hElNN
          (fun d dv hdv =>
            let ⟨hStr, hFF⟩ := hAllD d dv hdv
            let hExt : dv.allocExtent ≥ 0 := by simpa using List.all_eq_true.mp hExtNN dv (List.mem_of_getElem? hdv)
            let ⟨h1, h2⟩ := hAtSpec d dv hdv
            ⟨hStr, hExt, by rw [hFF]; dsimp only [foldFn]; cases inh.getD d false <;> rfl, h1, h2⟩)
          hContRaw hBuild
          (fun bn hbn => by rw [hfnN, Option.some.injEq] at hbn; subst bn; exact ⟨hRawDLen.trans hRawLen, hAtLen.trans hRawLen⟩)
      have hBufDims : buf.dims = rawDims := by
        unfold buildMakeBufferVal at hBuild
        cases hP : baseBuf.bufferAt atVals <;> simp only [hP, Except.ok.injEq] at hBuild <;> rw [← hBuild] <;> exact hDropEq
      have hCurP : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym buf :=
        curBufProps_of_aliasBack hEnv.hrLt hNMem hStEq hBackBuf fun _ =>
          ⟨rawBox, eRaw, hRawB, hEvRaw, fun c hc => (hContRaw c).mp fun i d hd => hc i d (hBufDims.symm ▸ hd)⟩
      have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env body1
          (match n.uncroppedSym with
           | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
           | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt := fun ht => by
        obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
        exact ⟨r1, f1, t1, ps, hP, hLkS, hBlk, by injection hEq1⟩
      exact stepPostInv_setRunning hTidLt
        (finish_owned_sym_bind hSa hSfi hSuf hTopT1 hTopF hBodySO (by simp only [stmtMaxVarId] at hNxt; omega)
          (hEnv.mono fun v hv => by simp only [stmtMentionsVar, hv, Bool.or_true])
          (localLocPairOk_kill_env hEnv.hLoc n.sym _) hCurP
          (fun _ => by simp [hShNone]; exact hBackBuf))
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

/-! ### Section 2: `cropOnly`, `sliceView`, and `transposeView` Alias Declarations -/

private theorem step_ownedDecls_alias_cropOnly {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {env envRaw : Env} {loc : LocalAllocMap}
    {n pa : BufferNode} {restOwned : List BufferNode} {p : Var} {tr : AliasTransform}
    {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}
    {noCrop : Bool} {rawBox : BoxExpr} {s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hNMem : n ∈ oc.ctx.ap.nodes) (hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur)
    (hParSome : oc.ctx.al.forest.parentOf? n.sym = some (p, tr))
    (hEdge : (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf)
    (hPaF : oc.ctx.ap.findNode? p = some pa)
    (ep : AliasEdgeProps oc.ctx.spec oc.ctx.fp oc.ctx.al.forest n.sym p tr n pa sf sinp o)
    (hEk : tr.emitKind = .cropOnly noCrop)
    (hRawB : oc.ctx.fp.rawBoundsAt rCur n.sym = some rawBox)
    (hRawLen : rawBox.length = n.expr.dims.length)
    (hRawSafe : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur) rawBox)
    (hOrigEq : (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds = rawBox)
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hDeclP := isDeclaredBuf_aliasParent hSuf hEdge
  have hHasChP : oc.ctx.al.forest.parentOf.any (fun (_, q, _) => q == p) = true :=
    List.any_eq_true.mpr ⟨(n.sym, p, tr), hEdge, by simp⟩
  have hShNone := sharedSym_none_of_parentSome hParSome
  rw [List.foldr_cons] at hSO hTopT; unfold emitBufferDecl at hSO hTopT
  simp only [hParSome, hEk, hOrigEq] at hSO hTopT
  cases noCrop with
  | true =>
    simp only [↓reduceIte] at hSO hTopT
    cases hSO with
    | cloneBuffer hBodySO =>
      rename_i body1; simp only [implementCopiesAux] at hAt
      cases hStep with
      | @step_cloneBuffer _ _ _ _ _ _ _ srcBuf hA hLk =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        obtain ⟨b0, hLk0, hParBack⟩ := hEnv.hBuf.hBack p hDeclP hHasChP (by simp [stmtMentionsVar])
        rw [hLk, Option.some.injEq] at hLk0; subst b0
        have hBack := outerBackingProps_cropOnly_noCrop hEdge hEk hParBack
        have hNotMut := notMut_of_noCrop_true_decl hEdge (by simp [hEk])
        have hCurP := curBufProps_of_aliasBack hEnv.hrLt hNMem hStEq hBack (fun hM => absurd hM hNotMut)
        have hSub1 : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.cloneBuffer n.sym (emitBackingSymForAlias oc.ctx.al p) body1) = true :=
          fun v hv => by simp [stmtMentionsVar, hv]
        have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env body1
            (match n.uncroppedSym with
             | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
             | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt := fun ht => by
          obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
          exact ⟨r1, f1, t1, ps, hP, hLkS, hBlk, by injection hEq1⟩
        exact stepPostInv_setRunning (sh' := cs.shared) hTidLt
          (finish_owned_sym_bind hSa hSfi hSuf hTopT1 hTopF hBodySO (by simp only [stmtMaxVarId] at hNxt; omega)
            (hEnv.mono hSub1) (localLocPairOk_kill_env hEnv.hLoc n.sym _) hCurP
            (fun _ => by simp [hShNone]; exact hBack))
          (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
      | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hSO hTopT
    cases hSO with
    | cropBuffer hBodySO =>
      rename_i body1; simp only [implementCopiesAux] at hAt
      cases hStep with
      | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds sh₁ hA hLk hEvBnd =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        obtain ⟨b0, hLk0, hParBack⟩ := hEnv.hBuf.hBack p hDeclP hHasChP (by simp [stmtMentionsVar])
        rw [hLk, Option.some.injEq] at hLk0; subst b0
        obtain ⟨_, hEvRaw⟩ := hEnv.hSc.evalOptIntervalList_to_raw hRawSafe (fun v hv => by simp [stmtMentionsVar, hv]) hEvBnd
        have hBack := outerBackingProps_cropOnly_crop hEnv.hrLt hEnv.hSc.hAncLV hEnv.hSc.hAg0 hStEq hEdge hEk hParBack hRawB hEvRaw
        have hCurP := curBufProps_of_aliasBack hEnv.hrLt hNMem hStEq hBack fun hMut => by
          have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
          obtain ⟨hBaseNb, hBaseRkFn⟩ := hParBack.hMutMeta hMutP
          have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
          have hELen : evalBounds.length = srcBuf.rank := by
            rw [hBaseRkFn pa hPaF, (evalPureBox_eq_ok_iff.mp hEvRaw).1, hRawLen, hEkV.rank_eq]
          obtain ⟨hCont, _⟩ := cropBuffer_containsCoord_and_backing (le_of_eq hELen) fun d _ _ hgd _ => by
            have hd : d < srcBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hELen; omega
            unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hBaseNb _ (List.getElem_mem hd)
          exact ⟨rawBox, evalBounds, hRawB, hEvRaw, fun c hc => ((hCont c).mp hc).2⟩
        have hSub1 : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.cropBuffer n.sym (emitBackingSymForAlias oc.ctx.al p) rawBox body1) = true :=
          fun v hv => by simp [stmtMentionsVar, hv]
        have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env body1
            (match n.uncroppedSym with
             | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
             | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt := fun ht => by
          obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
          exact ⟨r1, f1, t1, ps, hP, hLkS, hBlk, by injection hEq1⟩
        exact stepPostInv_setRunning hTidLt
          (finish_owned_sym_bind hSa hSfi hSuf hTopT1 hTopF hBodySO (by simp only [stmtMaxVarId] at hNxt; omega)
            (hEnv.mono hSub1) (localLocPairOk_kill_env hEnv.hLoc n.sym _) hCurP
            (fun _ => by simp [hShNone]; exact hBack))
          (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
      | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

private theorem step_ownedDecls_alias_sliceView {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {env envRaw : Env} {loc : LocalAllocMap}
    {n pa : BufferNode} {restOwned : List BufferNode} {p : Var} {tr : AliasTransform}
    {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}
    {slices : List (Option Expr)} {rawBox : BoxExpr} {s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur)
    (hParSome : oc.ctx.al.forest.parentOf? n.sym = some (p, tr))
    (hEdge : (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf)
    (ep : AliasEdgeProps oc.ctx.spec oc.ctx.fp oc.ctx.al.forest n.sym p tr n pa sf sinp o)
    (hEk : tr.emitKind = .sliceView slices)
    (hRawB : oc.ctx.fp.rawBoundsAt rCur n.sym = some rawBox)
    (hOrigEq : (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds = rawBox)
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hDeclP := isDeclaredBuf_aliasParent hSuf hEdge
  have hHasChP : oc.ctx.al.forest.parentOf.any (fun (_, q, _) => q == p) = true :=
    List.any_eq_true.mpr ⟨(n.sym, p, tr), hEdge, by simp⟩
  have hFr := emitBufferDecl_vars_fresh hEnv.hrLt (List.mem_filter.mp hNOwn).1
  obtain ⟨tmp, hTmp⟩ := Option.isSome_iff_exists.mp (oc.ctx.hal.viewTmpSyms_complete n.sym p tr hEdge (by simp [hEk]))
  rw [List.foldr_cons] at hSO hTopT; unfold emitBufferDecl at hSO hTopT
  simp only [hParSome, hEk, hTmp, hOrigEq] at hSO hTopT
  cases hSO with
  | sliceBuffer hBodySO =>
    rename_i body1; simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_sliceBuffer _ _ _ _ _ _ _ _ srcBuf vals sh₁ hA hLk hEvSl =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      obtain ⟨b0, hLk0, hParBack⟩ := hEnv.hBuf.hBack p hDeclP hHasChP (by simp [stmtMentionsVar])
      rw [hLk, Option.some.injEq] at hLk0; subst b0
      have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
      have hSlEq : tr.outputSlice = slices := (ep.bwd_outputSlice_eq hEkV.isBackward).trans hEkV.slices_eq.symm
      have hSlSafe : ∀ e, some e ∈ slices → ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) e := fun e he =>
        exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
          (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0)))
          (ep.outputSlice_safe (some e) (hSlEq.symm ▸ he) e rfl)
      have hSlPure : isPureExprOptList slices = true := isPureExprOptList_of_safe hSlSafe
      obtain ⟨_, hEvSlRaw⟩ := evalOptIntExprList_of_valRelOpt hSlPure
        (fun v hvM => let ⟨e, he, hm⟩ := mem_of_exprMentionsVarOptList hvM;
          hEnv.hSc.hValAg v (by simp [stmtMentionsVar, hvM]) ((hSlSafe e he).2.2 v hm)) hEvSl
      have hSlMapM := evalOptIntExprList_to_sliceMapM hSlPure hEvSlRaw
      have hSub1 : ∀ v, stmtMentionsVar v body1 = true →
          stmtMentionsVar v (.sliceBuffer tmp (emitBackingSymForAlias oc.ctx.al p) slices body1) = true :=
        fun v hv => by simp [stmtMentionsVar, hv]
      have hEnv1 : ScopeEnvInv oc envRawRoot rCur fuel (env.set tmp (.buf (srcBuf.sliceBuffer vals))) envRaw
          (killLoc tmp loc) [] [] (n :: restOwned) (stmtMentionsVar · body1) :=
        { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
          hSc := (hEnv.hSc.set_env_disj _ (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).1
            (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).2.2.1).mono hSub1
          hBuf := (scopeBufEnvOk_set_nonDecl hEnv.hBuf hEnv.hrLt hNOwn _ (.inr (.inr hTmp))).mono hSub1
          hLoc := localLocPairOk_kill_env hEnv.hLoc tmp _
          hRootCrops := hEnv.hRootCrops
          hOwnedRaw := hEnv.hOwnedRaw }
      have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag?
          (env.set tmp (.buf (srcBuf.sliceBuffer vals))) body1
          (.cropBuffer n.sym tmp rawBox (match n.uncroppedSym with
            | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
            | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) nxt := fun ht => by
        obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
        exact ⟨r1, f1, t1, ps, hP,
          step_topPipe_env_lookup hLkS (var_ne_pipeSemSym_of_bufOrAux hP (.inr (.inr (.inr ⟨n.sym, hTmp⟩)))),
          hBlk, by injection hEq1⟩
      exact stepPostInv_setRunning hTidLt
        (.declMid isTopPipe hSa hSfi hSuf hTopT1 hTopF rfl
          (.aliasCrop p tr tmp srcBuf (srcBuf.sliceBuffer vals) rawBox hEdge hTmp hRawB hOrigEq.symm hParBack
            (by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]) (.inl ⟨slices, vals, hEk, hSlMapM, rfl⟩))
          hBodySO (by simp only [stmtMaxVarId] at hNxt; omega) hEnv1)
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

private theorem step_ownedDecls_alias_transposeView {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {env envRaw : Env} {loc : LocalAllocMap}
    {n : BufferNode} {restOwned : List BufferNode} {p : Var} {tr : AliasTransform}
    {perm : List (Option Nat)} {noCrop : Bool} {rawBox : BoxExpr} {s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur)
    (hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur)
    (hParSome : oc.ctx.al.forest.parentOf? n.sym = some (p, tr))
    (hEdge : (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .transposeView perm noCrop)
    (hRawB : oc.ctx.fp.rawBoundsAt rCur n.sym = some rawBox)
    (hOrigEq : (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds = rawBox)
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
  have hDeclP := isDeclaredBuf_aliasParent hSuf hEdge
  have hHasChP : oc.ctx.al.forest.parentOf.any (fun (_, q, _) => q == p) = true :=
    List.any_eq_true.mpr ⟨(n.sym, p, tr), hEdge, by simp⟩
  have hShNone := sharedSym_none_of_parentSome hParSome
  have hFr := emitBufferDecl_vars_fresh hEnv.hrLt hNMem
  rw [List.foldr_cons] at hSO hTopT; unfold emitBufferDecl at hSO hTopT
  simp only [hParSome, hEk, hOrigEq] at hSO hTopT
  cases noCrop with
  | true =>
    simp only [↓reduceIte] at hSO hTopT
    cases hSO with
    | transpose hBodySO =>
      rename_i body1; simp only [implementCopiesAux] at hAt
      cases hStep with
      | @step_transpose _ _ _ _ _ _ _ _ srcBuf hA hLk =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        obtain ⟨b0, hLk0, hParBack⟩ := hEnv.hBuf.hBack p hDeclP hHasChP (by simp [stmtMentionsVar])
        rw [hLk, Option.some.injEq] at hLk0; subst b0
        have hBack := outerBackingProps_transposeView hEnv.hrLt hEnv.hSc.hAncLV hEnv.hSc.hAg0 hStEq hEdge hEk hParBack (.inl ⟨rfl, rfl⟩)
        have hNotMut := notMut_of_noCrop_true_decl hEdge (by simp [hEk])
        have hCurP := curBufProps_of_aliasBack hEnv.hrLt hNMem hStEq hBack (fun hM => absurd hM hNotMut)
        have hSub1 : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.transpose n.sym (emitBackingSymForAlias oc.ctx.al p) perm body1) = true :=
          fun v hv => by simp [stmtMentionsVar, hv]
        have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env body1
            (match n.uncroppedSym with
             | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
             | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt := fun ht => by
          obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
          exact ⟨r1, f1, t1, ps, hP, hLkS, hBlk, by injection hEq1⟩
        exact stepPostInv_setRunning (sh' := cs.shared) hTidLt
          (finish_owned_sym_bind hSa hSfi hSuf hTopT1 hTopF hBodySO (by simp only [stmtMaxVarId] at hNxt; omega)
            (hEnv.mono hSub1) (localLocPairOk_kill_env hEnv.hLoc n.sym _) hCurP
            (fun _ => by simp [hShNone]; exact hBack))
          (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
      | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | false =>
    obtain ⟨tmp, hTmp⟩ := Option.isSome_iff_exists.mp (oc.ctx.hal.viewTmpSyms_complete n.sym p tr hEdge (by simp [hEk]))
    simp only [Bool.false_eq_true, ↓reduceIte, hTmp] at hSO hTopT
    cases hSO with
    | transpose hBodySO =>
      rename_i body1; simp only [implementCopiesAux] at hAt
      cases hStep with
      | @step_transpose _ _ _ _ _ _ _ _ srcBuf hA hLk =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        obtain ⟨b0, hLk0, hParBack⟩ := hEnv.hBuf.hBack p hDeclP hHasChP (by simp [stmtMentionsVar])
        rw [hLk, Option.some.injEq] at hLk0; subst b0
        have hSub1 : ∀ v, stmtMentionsVar v body1 = true →
            stmtMentionsVar v (.transpose tmp (emitBackingSymForAlias oc.ctx.al p) perm body1) = true :=
          fun v hv => by simp [stmtMentionsVar, hv]
        have hEnv1 : ScopeEnvInv oc envRawRoot rCur fuel (env.set tmp (.buf (srcBuf.transpose perm))) envRaw
            (killLoc tmp loc) [] [] (n :: restOwned) (stmtMentionsVar · body1) :=
          { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
            hSc := (hEnv.hSc.set_env_disj _ (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).1
              (hFr.2.2.2.2.2.2.2.2.2.2.2.2 tmp hTmp).2.2.1).mono hSub1
            hBuf := (scopeBufEnvOk_set_nonDecl hEnv.hBuf hEnv.hrLt hNOwn _ (.inr (.inr hTmp))).mono hSub1
            hLoc := localLocPairOk_kill_env hEnv.hLoc tmp _
            hRootCrops := hEnv.hRootCrops
            hOwnedRaw := hEnv.hOwnedRaw }
        have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag?
            (env.set tmp (.buf (srcBuf.transpose perm))) body1
            (.cropBuffer n.sym tmp rawBox (match n.uncroppedSym with
              | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
              | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) nxt := fun ht => by
          obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
          exact ⟨r1, f1, t1, ps, hP,
            step_topPipe_env_lookup hLkS (var_ne_pipeSemSym_of_bufOrAux hP (.inr (.inr (.inr ⟨n.sym, hTmp⟩)))),
            hBlk, by injection hEq1⟩
        exact stepPostInv_setRunning (sh' := cs.shared) hTidLt
          (.declMid isTopPipe hSa hSfi hSuf hTopT1 hTopF rfl
            (.aliasCrop p tr tmp srcBuf (srcBuf.transpose perm) rawBox hEdge hTmp hRawB hOrigEq.symm hParBack
              (by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]) (.inr ⟨perm, hEk, rfl⟩))
            hBodySO (by simp only [stmtMaxVarId] at hNxt; omega) hEnv1)
          (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
      | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

/-- Step helper for `ExecStmtSpec.ownedDecls` when `parentOf? n.sym = some (p, tr)` (alias view). -/
private theorem step_ownedDecls_alias {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {env envRaw : Env} {loc : LocalAllocMap} {n : BufferNode} {restOwned : List BufferNode}
    {p : Var} {tr : AliasTransform} {s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa)
    (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hParSome : oc.ctx.al.forest.parentOf? n.sym = some (p, tr))
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hEdge : (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf :=
    (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hParSome
  have hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur := (sortNodesByAliasDepth_perm _ _).subset (hSuf.subset List.mem_cons_self)
  have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
  obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  have hNB := findNode?_basic oc.ctx.hf hfnN
  have hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur := by
    simp only [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hNOwn
    rw [← hNB.storeAt_eq]; exact hNOwn.2.2
  obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (oc.ctx.hal.edges_valid n.sym p tr hEdge).unpack
  have hChEq : ch = n := Option.some.inj (hChF.symm.trans hfnN); subst ch
  obtain ⟨rawBox, _, hRawB, _, hRawLen, _, hRawSafe, _, _⟩ := oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
  rw [hbS] at hRawB
  have hOrigEq : (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds = rawBox := by
    rw [hNB.storeAt_eq.trans hStEq, hRawB]; rfl
  cases hEk : tr.emitKind with
  | shiftedMakeBuffer offs inh =>
    exact step_ownedDecls_alias_shifted hSa hSfi hSuf hParSome hEdge hEk hTopT hTopF hSO hNxt hEnv hAt hStep
  | cropOnly noCrop =>
    exact step_ownedDecls_alias_cropOnly hSa hSfi hSuf hNMem hStEq hParSome hEdge hPaF ep hEk hRawB hRawLen hRawSafe hOrigEq hTopT hTopF hSO hNxt hEnv hAt hStep
  | sliceView slices =>
    exact step_ownedDecls_alias_sliceView hSa hSfi hSuf hNOwn hParSome hEdge ep hEk hRawB hOrigEq hTopT hTopF hSO hNxt hEnv hAt hStep
  | transposeView perm noCrop =>
    exact step_ownedDecls_alias_transposeView hSa hSfi hSuf hNOwn hStEq hParSome hEdge hEk hRawB hOrigEq hTopT hTopF hSO hNxt hEnv hAt hStep

/-- Step helper for `ExecStmtSpec.ownedDecls`. -/
theorem step_ownedDecls {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {env envRaw : Env} {loc : LocalAllocMap} {remOwned : List BufferNode} {rawS s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa)
    (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : remOwned <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = rawS)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hRaw : rawS = remOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
    (hSO : SameOuterStmt loc rawS s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] remOwned (stmtMentionsVar · s1))
    (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs')
    (hDone : remOwned = [] → StepPostInv oc envRawRoot tag? phaseW? tid k cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  cases remOwned with
  | nil => exact hDone rfl
  | cons n rest =>
    subst rawS
    cases hPar : oc.ctx.al.forest.parentOf? n.sym with
    | none => exact step_ownedDecls_root hSa hSfi hSuf hPar hTopT hTopF hSO hNxt hEnv hN0Le hAt hStep
    | some pr => exact step_ownedDecls_alias hSa hSfi hSuf hPar hTopT hTopF hSO hNxt hEnv hAt hStep

/-! ### Section 3: Mid-Declaration Steps (`step_declMid`) -/

private theorem step_declMid_rootCrop {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {env envRaw : Env} {loc : LocalAllocMap}
    {n : BufferNode} {restOwned : List BufferNode} {sh : Var} {shBuf : BufferVal}
    {origBox : BoxExpr} {s1 : Stmt} {nxt : Nat} {isTopPipe : Bool}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hNMem : n ∈ oc.ctx.ap.nodes) (hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur)
    (hSh : oc.ctx.al.forest.sharedSym? n.sym = some sh)
    (hRawB : oc.ctx.fp.rawBoundsAt rCur n.sym = some origBox)
    (hLkSh : env.lookupBuf sh = some shBuf)
    (hBkGe : ∀ id, shBuf.backing = .alloc id → oc.N₀ ≤ id.id)
    (hNbSh : NonBroadcast shBuf) (hRkSh : shBuf.rank = n.expr.dims.length) (hCMSh : CoordMapInRange shBuf)
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      (.cropBuffer n.sym sh origBox (match n.uncroppedSym with
        | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
        | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc (.cropBuffer n.sym sh origBox (match n.uncroppedSym with
        | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
        | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  obtain ⟨rawBox', _, hRawB', _, hRawLen, _, hRawSafe, _, _⟩ := oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
  rw [hbS, hRawB, Option.some.injEq] at hRawB'; subst rawBox'
  cases hSO with
  | cropBuffer hBodySO =>
    rename_i body1; simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds sh₁ hA hLk hEvBnd =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      rw [hLkSh, Option.some.injEq] at hLk; subst srcBuf
      obtain ⟨_, hEvRaw⟩ := hEnv.hSc.evalOptIntervalList_to_raw hRawSafe (fun v hv => by simp [stmtMentionsVar, hv]) hEvBnd
      have hELen : evalBounds.length = shBuf.rank := by rw [hRkSh, (evalPureBox_eq_ok_iff.mp hEvRaw).1, hRawLen]
      obtain ⟨hCont, _⟩ := cropBuffer_containsCoord_and_backing (le_of_eq hELen) fun d _ _ hgd _ => by
        have hd : d < shBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hELen; omega
        unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hNbSh _ (List.getElem_mem hd)
      have hCurP : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym (shBuf.cropBuffer evalBounds) :=
        curBufProps_of_owned hEnv.hrLt hNMem hStEq
          (fun id hBk hLt => absurd (hBkGe id (cropBuffer_backing_alloc shBuf evalBounds id hBk)) (Nat.not_le_of_lt hLt))
          (coordMapInRange_cropBuffer hCMSh evalBounds)
          (fun _ => ⟨cropBuffer_nonBroadcast hNbSh evalBounds, fun bn hbn => by
            rw [hfnN, Option.some.injEq] at hbn; subst bn; exact (cropBuffer_rank shBuf evalBounds).trans hRkSh⟩)
          (fun _ => ⟨origBox, evalBounds, hRawB, hEvRaw, fun c hc => ((hCont c).mp hc).2⟩)
      have hBackSh : OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym shBuf :=
        outerBackingProps_of_local hBkGe hCMSh
          (fun _ bn hbn => by rw [hfnN, Option.some.injEq] at hbn; subst bn; exact hRkSh)
          (fun _ => ⟨hNbSh, fun bn hbn => by rw [hfnN, Option.some.injEq] at hbn; subst bn; exact hRkSh⟩)
      have hSub1 : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.cropBuffer n.sym sh origBox body1) = true :=
        fun v hv => by simp [stmtMentionsVar, hv]
      have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env body1
          (match n.uncroppedSym with
           | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
           | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt := fun ht => by
        obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
        exact ⟨r1, f1, t1, ps, hP, hLkS, hBlk, by injection hEq1⟩
      exact stepPostInv_setRunning hTidLt
        (finish_owned_sym_bind hSa hSfi hSuf hTopT1 hTopF hBodySO (by simp only [stmtMaxVarId] at hNxt; omega)
          (hEnv.mono hSub1) (localLocPairOk_kill_env hEnv.hLoc n.sym _) hCurP
          (fun _ => by rw [hSh]; exact ⟨shBuf, hLkSh, hBackSh⟩))
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

private theorem step_declMid_aliasCrop {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {env envRaw : Env} {loc : LocalAllocMap}
    {n : BufferNode} {restOwned : List BufferNode} {p tmp : Var} {tr : AliasTransform}
    {baseBuf tmpBuf : BufferVal} {childBox : BoxExpr} {s1 : Stmt} {nxt : Nat} {isTopPipe : Bool}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hNMem : n ∈ oc.ctx.ap.nodes) (hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur)
    (hEdge : (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf)
    (hRawB : oc.ctx.fp.rawBoundsAt rCur n.sym = some childBox)
    (hParBack : OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw p baseBuf)
    (hLkTmp : env.lookupBuf tmp = some tmpBuf)
    (hTmpKind : (∃ slices sliceVals, tr.emitKind = .sliceView slices ∧
        (slices.mapM fun s? => match s? with
          | none => (.ok none : Except EvalError (Option Int))
          | some e => (evalPureInt oc.ctx.opEnv.exprFns envRaw e).map some) = .ok sliceVals ∧
        tmpBuf = baseBuf.sliceBuffer sliceVals) ∨
      (∃ perm, tr.emitKind = .transposeView perm false ∧ tmpBuf = baseBuf.transpose perm))
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      (.cropBuffer n.sym tmp childBox (match n.uncroppedSym with
        | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
        | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc (.cropBuffer n.sym tmp childBox (match n.uncroppedSym with
        | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
        | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  obtain ⟨rawBox', _, hRawB', _, hRawLen, _, hRawSafe, _, _⟩ := oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
  rw [hbS, hRawB, Option.some.injEq] at hRawB'; subst rawBox'
  have hShNone := sharedSym_none_of_parentSome ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mpr hEdge)
  cases hSO with
  | cropBuffer hBodySO =>
    rename_i body1; simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds sh₁ hA hLk hEvBnd =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      rw [hLkTmp, Option.some.injEq] at hLk; subst srcBuf
      obtain ⟨_, hEvRaw⟩ := hEnv.hSc.evalOptIntervalList_to_raw hRawSafe (fun v hv => by simp [stmtMentionsVar, hv]) hEvBnd
      have hBack : OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym (tmpBuf.cropBuffer evalBounds) := by
        rcases hTmpKind with ⟨slices, sliceVals, hEk, hSlM, rfl⟩ | ⟨perm, hEk, rfl⟩
        · exact outerBackingProps_sliceView hEnv.hrLt hEnv.hSc.hAncLV hEnv.hSc.hAg0 hStEq hEdge hEk hParBack hSlM hRawB hEvRaw
        · exact outerBackingProps_transposeView hEnv.hrLt hEnv.hSc.hAncLV hEnv.hSc.hAg0 hStEq hEdge hEk hParBack
            (.inr ⟨rfl, childBox, evalBounds, hRawB, hEvRaw, rfl⟩)
      have hCurP : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym (tmpBuf.cropBuffer evalBounds) :=
        curBufProps_of_aliasBack hEnv.hrLt hNMem hStEq hBack fun hMut => by
          obtain ⟨_, hRkFn⟩ := hBack.hMutMeta hMut
          have hRkTmp : tmpBuf.rank = n.expr.dims.length := (cropBuffer_rank tmpBuf evalBounds).symm.trans (hRkFn n hfnN)
          have hELen : evalBounds.length = tmpBuf.rank := by rw [hRkTmp, (evalPureBox_eq_ok_iff.mp hEvRaw).1, hRawLen]
          have hMutP := (isMutableRoot_edge_iff hEdge).mp hMut
          obtain ⟨hBaseNb, hBaseRkFn⟩ := hParBack.hMutMeta hMutP
          obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (oc.ctx.hal.edges_valid n.sym p tr hEdge).unpack
          have hChEq : ch = n := Option.some.inj (hChF.symm.trans hfnN); subst ch
          have hNbTmp : NonBroadcast tmpBuf := by
            rcases hTmpKind with ⟨slices, sliceVals, hEk, hSlM, rfl⟩ | ⟨perm, hEk, rfl⟩
            · have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
              have hLen : sliceVals.length ≤ baseBuf.rank := by
                rw [hBaseRkFn pa hPaF, (list_mapM_except_ok_iff.mp hSlM).1]; exact hEkV.slices_len_le
              exact (sliceBuffer_props hLen hParBack.hCM).2.1 hBaseNb
            · have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
              exact (transpose_nonBroadcast_props hBaseNb (hBaseRkFn pa hPaF) (hEkV.rank_eq ▸ hEkV.bijective)).2.2.2.1
          obtain ⟨hCont, _⟩ := cropBuffer_containsCoord_and_backing (le_of_eq hELen) fun d _ _ hgd _ => by
            have hd : d < tmpBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hELen; omega
            unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hNbTmp _ (List.getElem_mem hd)
          exact ⟨childBox, evalBounds, hRawB, hEvRaw, fun c hc => ((hCont c).mp hc).2⟩
      have hSub1 : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.cropBuffer n.sym tmp childBox body1) = true :=
        fun v hv => by simp [stmtMentionsVar, hv]
      have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env body1
          (match n.uncroppedSym with
           | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
           | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt := fun ht => by
        obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
        exact ⟨r1, f1, t1, ps, hP, hLkS, hBlk, by injection hEq1⟩
      exact stepPostInv_setRunning hTidLt
        (finish_owned_sym_bind hSa hSfi hSuf hTopT1 hTopF hBodySO (by simp only [stmtMaxVarId] at hNxt; omega)
          (hEnv.mono hSub1) (localLocPairOk_kill_env hEnv.hLoc n.sym _) hCurP
          (fun _ => by simp [hShNone]; exact hBack))
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

private theorem step_declMid_uncropped {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {env envRaw : Env} {loc : LocalAllocMap}
    {n : BufferNode} {restOwned : List BufferNode} {u : Var} {curBuf : BufferVal}
    {s1 : Stmt} {nxt : Nat} {isTopPipe : Bool}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur)
    (hUnc : n.uncroppedSym = some u)
    (hLkN : env.lookupBuf n.sym = some curBuf)
    (hCurP : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym curBuf)
    (hBackSpec : oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true →
      match oc.ctx.al.forest.sharedSym? n.sym with
      | some sh => ∃ backBuf, env.lookupBuf sh = some backBuf ∧
          OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym backBuf
      | none => OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym curBuf)
    (hTopT : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag? env s1
      (.cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) nxt)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc (.cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
  obtain ⟨_, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  have hNB := findNode?_basic oc.ctx.hf hfnN
  have hFr := emitBufferDecl_vars_fresh hEnv.hrLt hNMem
  cases hSO with
  | cloneBuffer hBodySO =>
    rename_i body1; simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_cloneBuffer _ _ _ _ _ _ _ srcBuf hA hLk =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      rw [hLkN, Option.some.injEq] at hLk; subst srcBuf
      have hUNeN : u ≠ n.sym := hFr.2.2.2.2.2.2.2.1 u hUnc
      have hSub1 : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.cloneBuffer u n.sym body1) = true :=
        fun v hv => by simp [stmtMentionsVar, hv]
      have hNotOut : n.sym ∉ oc.ctx.spec.outputs := by
        simp only [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hNOwn
        intro hO; have := hNB.isOutput_eq; rw [hNOwn.2.1.1.1.2, decide_eq_true_eq.mpr (hbS ▸ hO)] at this; cases this
      have hExtNone : extOutAliasBaseSym? oc.ctx.al n.sym = none := by
        unfold extOutAliasBaseSym?; split
        · rw [AliasedPipeline.spec, oc.ctx.ha.spec_eq]
          have : oc.ctx.spec.outputs.idxOf? n.sym = none := by
            cases h : oc.ctx.spec.outputs.idxOf? n.sym with
            | none => rfl
            | some idx =>
              have hGet : oc.ctx.spec.outputs[idx]? = some n.sym := by
                have hP := List.idxOf?_eq_some_iff.mp h
                rw [List.getElem?_eq_getElem hP.1]; exact congrArg some hP.2.1
              exact absurd (List.mem_of_getElem? hGet) hNotOut
          simp [this]
        · rfl
      have hInUseLk : (env.set u (.buf curBuf.clone)).lookupBuf (inputSymForUse oc.ctx.ap n.sym) = some curBuf := by
        unfold inputSymForUse; rw [hfnN]; dsimp only; split
        · simp only [hUnc, Option.getD_some, Env.lookupBuf, Env.set_same, Option.bind_some, RuntimeVal.asBuf?, BufferVal.clone]
        · rw [Env.lookupBuf, Env.set_ne env _ hUNeN.symm]; exact hLkN
      have hBackChoice : ∃ backBuf : BufferVal,
          oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true →
          (env.set u (.buf curBuf.clone)).lookupBuf (emitBackingSymForAlias oc.ctx.al n.sym) = some backBuf ∧
          OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym backBuf := by
        by_cases hCh : oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true
        · have hB := hBackSpec hCh
          unfold emitBackingSymForAlias; rw [hExtNone]; unfold AliasedPipeline.backingSymForAlias
          cases hSh : oc.ctx.al.forest.sharedSym? n.sym with
          | some sh =>
            rw [hSh] at hB; dsimp only at hB ⊢; obtain ⟨bb, hLkB, hPB⟩ := hB
            exact ⟨bb, fun _ => ⟨by rw [Env.lookupBuf, Env.set_ne env _ ((hFr.2.2.2.2.2.2.2.2.2.2.1 n.sym sh hSh).2 u hUnc)]; exact hLkB, hPB⟩⟩
          | none => rw [hSh] at hB; dsimp only at hB ⊢; exact ⟨curBuf, fun _ => ⟨hInUseLk, hB⟩⟩
        · exact ⟨curBuf, fun h => absurd h hCh⟩
      obtain ⟨backBuf, hBackP⟩ := hBackChoice
      have hBuf' := hEnv.hBuf.step_owned hEnv.hrLt hNOwn hSub1
        (fun w _ hNeU _ _ => Env.set_ne env _ (hNeU u hUnc))
        (by rw [Env.lookupBuf, Env.set_ne env _ hUNeN.symm]; exact hLkN) hCurP hInUseLk ⟨hCurP.hOuterView, hCurP.hMutMeta⟩ hBackP
      have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel (env.set u (.buf curBuf.clone)) envRaw (killLoc u loc)
          [] [] restOwned (stmtMentionsVar · body1) :=
        { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
          hSc := (hEnv.hSc.set_env_disj _ (hFr.2.1 u hUnc) (hFr.2.2.2.2.2.1 u hUnc)).mono hSub1
          hBuf := hBuf', hLoc := localLocPairOk_kill_env hEnv.hLoc u _
          hRootCrops := hEnv.hRootCrops
          hOwnedRaw := ownedRawEvalOk_step_owned hEnv.hOwnedRaw hEnv.hrLt hNOwn hCurP }
      have hTopT1 : isTopPipe = true → TopPipeDeclInv oc rCur fuel sa sfi tag?
          (env.set u (.buf curBuf.clone)) body1
          (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) nxt := fun ht => by
        obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
        exact ⟨r1, f1, t1, ps, hP,
          step_topPipe_env_lookup hLkS (var_ne_pipeSemSym_of_bufOrAux hP (.inr (.inl ⟨n, hNMem, hUnc⟩))),
          hBlk, by injection hEq1⟩
      exact stepPostInv_setRunning (sh' := cs.shared) hTidLt
        (.ownedDecls isTopPipe hSa hSfi (suffix_of_cons_suffix hSuf) hTopT1 hTopF rfl hBodySO
          (by simp only [stmtMaxVarId] at hNxt; omega) hEnv')
        (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

/-- Step helper for `ExecStmtSpec.declMid` (`rootCrop`, `aliasCrop`, `uncropped`). -/
theorem step_declMid {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {env envRaw : Env} {loc : LocalAllocMap} {n : BufferNode} {restOwned : List BufferNode}
    {withClone rawMid s1 : Stmt} {nxt : Nat} {isTopPipe : Bool}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa)
    (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = rawMid)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hWC : withClone = (match n.uncroppedSym with
      | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
      | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)))
    (hMid : DeclMidKind oc rCur env envRaw n withClone rawMid)
    (hSO : SameOuterStmt loc rawMid s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur := (sortNodesByAliasDepth_perm _ _).subset (hSuf.subset List.mem_cons_self)
  have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
  obtain ⟨_, _, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  have hNB := findNode?_basic oc.ctx.hf hfnN
  have hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur := by
    simp only [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hNOwn
    rw [← hNB.storeAt_eq]; exact hNOwn.2.2
  subst withClone
  cases hMid with
  | rootCrop sh shBuf origBox _ hSh hRawB _ hLkSh hBkGe hNbSh hRkSh hCMSh =>
    exact step_declMid_rootCrop hSa hSfi hSuf hNMem hStEq hSh hRawB hLkSh hBkGe hNbSh hRkSh hCMSh hTopT hTopF hSO hNxt hEnv hAt hStep
  | aliasCrop p tr tmp baseBuf tmpBuf childBox hEdge _ hRawB _ hParBack hLkTmp hTmpKind =>
    exact step_declMid_aliasCrop hSa hSfi hSuf hNMem hStEq hEdge hRawB hParBack hLkTmp hTmpKind hTopT hTopF hSO hNxt hEnv hAt hStep
  | uncropped u curBuf restBody hUnc hWCEq hLkN hCurP hBackSpec =>
    have hRestEq : restBody = restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi) := by
      rw [hUnc] at hWCEq; exact (Stmt.cloneBuffer.inj hWCEq).2.2.symm
    subst restBody
    exact step_declMid_uncropped hSa hSfi hSuf hNOwn hUnc hLkN hCurP hBackSpec hTopT hTopF hSO hNxt hEnv hAt hStep

end Slinky.Builder
