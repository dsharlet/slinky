/-
SimInv.backToParent and makeLoop unified soundness and completeness (`StmtSpec`).
-/

module

public import Slinky.Builder.Soundness.CopyFunc
public import Slinky.Builder.Soundness.OwnedNodes
public import Slinky.Builder.Soundness.LoopCrops

@[expose] public section

namespace Slinky.Builder

section LiveDomHelpers
variable {ctx : SimCtx} {r : LoopRef} {i step : Int} {parEnv env : Env} {parLive live : LiveMap}
  {done : DonePred} {st : RuntimeState} {cropped : List Var}

private theorem EnterLoopInv.live_of_par (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    {v : Var} {info0 : LiveBufInfo} (hPL : parLive v = some info0) : ∃ info, live v = some info :=
  Option.isSome_iff_exists.mp (by rw [h.hLiveDom, hPL]; rfl)
private theorem EnterLoopInv.par_of_live (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    {v : Var} {info : LiveBufInfo} (hLv : live v = some info) : ∃ info0, parLive v = some info0 :=
  Option.isSome_iff_exists.mp (by rw [← h.hLiveDom, hLv]; rfl)
private theorem notIn_cons_of_nodup {α : Type _} {f : α → Var} {x : α} {rest : List α}
    (hNd : ((x :: rest).map f).Nodup) (hNotIn : ∀ m ∈ x :: rest, f m ∉ cropped) : ∀ m ∈ rest, f m ∉ f x :: cropped :=
  fun m hm => by simp only [List.mem_cons, not_or]; exact ⟨fun h => (List.nodup_cons.mp hNd).1 (List.mem_map.mpr ⟨m, hm, h⟩), hNotIn m (List.mem_cons_of_mem _ hm)⟩
end LiveDomHelpers

private abbrev emitLoopCropsFold (al : AliasedPipeline) (r : LoopRef) (nodes : List BufferNode) (body : Stmt) : Stmt :=
  nodes.foldr (fun n acc => if al.isExtReadOnlyRoot n.sym then acc
    else match al.folded.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body

private theorem emitLoopCrops_enter_core {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis}
    (hFind : ctx.ap.findScope? r = some sa) {body : Stmt} :
    ∀ (nodes : List BufferNode) {parEnv env : Env} {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ n ∈ nodes, n ∈ loopCropNodes ctx.ap r) → (nodes.map (·.sym)).Nodup → (∀ n ∈ nodes, n.sym ∉ cropped) →
      EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped →
      (∀ {out}, EvalStmt ctx.rtEnv env st (emitLoopCropsFold ctx.al r nodes body) out →
        ∃ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) ∧ EvalStmt ctx.rtEnv env' st body out) ∧
      (CompleteCtx ctx → ∃ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) ∧
        ∀ out, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env' st body out → EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (emitLoopCropsFold ctx.al r nodes body) out)
  | [], _, env, _, live, _, _, _, _, _, _, hEnt => ⟨fun hEv => ⟨env, live, by simpa using hEnt, hEv⟩, fun _ => ⟨env, live, by simpa using hEnt, fun _ h => h⟩⟩
  | n :: rest, parEnv, _, parLive, _, done, st, cropped, hSub, hNd, hNotIn, hEnt => by
    have hnMemLC := hSub n List.mem_cons_self; obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha (List.mem_filter.mp hnMemLC).1
    have hRest : ∀ {e1 l1}, EnterLoopInv ctx r iterVal stepVal parEnv e1 parLive l1 done st (n.sym :: cropped) → _ :=
      fun hEnt1 => emitLoopCrops_enter_core (body := body) hFind rest (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) (List.nodup_cons.mp hNd).2 (notIn_cons_of_nodup hNd hNotIn) hEnt1
    cases hRo : ctx.al.isExtReadOnlyRoot n.sym with
    | true =>
      obtain ⟨hS, hC⟩ := hRest (hEnt.skipExtReadOnlyStep hnMemLC hRo)
      exact ⟨fun hEv => let ⟨e', l', hE', hB'⟩ := hS (by simpa [emitLoopCropsFold, hRo] using hEv); ⟨e', l', hE'.congr_cropped fun _ => by simp [or_left_comm], hB'⟩,
        fun cctx => let ⟨e', l', hE', hL⟩ := hC cctx; ⟨e', l', hE'.congr_cropped fun _ => by simp [or_left_comm], fun out hB => by simpa [emitLoopCropsFold, hRo] using hL out hB⟩⟩
    | false =>
      obtain ⟨_, curBox, _, hCurB, _, _, _, hCurSafe, _⟩ := ctx.hf.bounds_complete r hEnt.hrLt n.expr hbMem
      refine ⟨fun hEv => ?_, fun cctx => ?_⟩
      · simp only [emitLoopCropsFold, List.foldr_cons, hRo, Bool.false_eq_true, ↓reduceIte, hbSym ▸ hCurB] at hEv
        cases hEv with | cropBuffer hLk hEvList hBody =>
          obtain ⟨hEvPure, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hCurSafe)).mp hEvList
          obtain ⟨_, _, hLk1, hEnt1⟩ := hEnt.cropBufStep hFind hnMemLC hRo (hNotIn n List.mem_cons_self) (hbSym ▸ hCurB) (ctx.hRef.exprFns_eq ▸ hEvPure)
          rw [hLk1, Option.some.injEq] at hLk; subst hLk
          obtain ⟨e', l', hE', hB'⟩ := (hRest hEnt1).1 hBody; exact ⟨e', l', hE'.congr_cropped fun _ => by simp [or_left_comm], hB'⟩
      · have hnc : n.expr.constant.isNone = true := by
          have hF := (List.mem_filter.mp hnMemLC).2; simp_bool at hF; have hC := (ctx.ha.nodeValid hbMem (hbSym ▸ hfn)).isConstant_eq
          rw [hF.1.1.1.2] at hC; cases hcb : n.expr.constant <;> simp [hcb] at hC ⊢
        obtain ⟨eCurBox, hEvCurB⟩ := cctx.evalCurBounds_ok_env hEnt.hrLt hEnt.hAg0 hEnt.foldIntEnv hbMem hnc hCurB
        obtain ⟨_, _, hLk1, hEnt1⟩ := hEnt.cropBufStep hFind hnMemLC hRo (hNotIn n List.mem_cons_self) (hbSym ▸ hCurB) hEvCurB
        obtain ⟨e', l', hE', hL⟩ := (hRest hEnt1).2 cctx
        exact ⟨e', l', hE'.congr_cropped fun _ => by simp [or_left_comm], fun out hB => by
          simp only [emitLoopCropsFold, List.foldr_cons, hRo, Bool.false_eq_true, ↓reduceIte, hbSym ▸ hCurB]
          exact EvalStmtValid.cropBuffer hLk1 (by rw [ctx.hRef.exprFns_eq]; exact (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hCurSafe)).mpr ⟨hEvCurB, rfl⟩) (hL out hB)⟩

/-- Transfer `SimInv` back from child scope `r ≥ 1` (`env_r`, `live_r`, `done₁`, `st₁`)
    to parent scope `parentOf r` (`parEnv`, `parLive`, `done₁`, `st₁`) after one loop iteration. -/
theorem SimInv.backToParent {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env_r : Env}
    {parLive live_r : LiveMap} {done₀ done₁ : DonePred} {st₀ st₁ : RuntimeState} {cropped : List Var}
    (hEnt : EnterLoopInv ctx r iterVal stepVal parEnv env_r parLive live_r done₀ st₀ cropped)
    (hInv1 : SimInv ctx r env_r live_r done₁ st₁) :
    SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done₁ st₁ :=
  { hr := hEnt.hInvPar.hr, hHeapLen := hInv1.hHeapLen, hFrame := hInv1.hFrame
    hAg0 := hEnt.hInvPar.hAg0, hAncLV := hEnt.hInvPar.hAncLV, hHoist := hEnt.hInvPar.hHoist
    hExtIn := hEnt.hInvPar.hExtIn, hConst := hEnt.hInvPar.hConst, hExtOutClones := hEnt.hInvPar.hExtOutClones
    hLiveSound := hEnt.hInvPar.hLiveSound, hLiveDisj := hEnt.hInvPar.hLiveDisj
    hExtOut := fun j v ob0 hj hob0 =>
      let ⟨curOb, hEO0⟩ := hEnt.hInvPar.hExtOut j v ob0 hj hob0
      let ⟨_, hEO1⟩ := hInv1.hExtOut j v ob0 hj hob0
      ⟨curOb, { hEO0 with done_ok := hEO1.done_ok }⟩
    hLiveProps := fun b info0 hfb hLv0 => by
      have hLP0 := hEnt.hInvPar.hLiveProps b info0 hfb hLv0; obtain ⟨info1, hLv1⟩ := hEnt.live_of_par hLv0
      obtain ⟨hRS, hRB, hDims, _, hTR, _, _, _, _, hFull, _, _⟩ := hEnt.hLiveSameBase b.sym info0 info1 hLv0 hLv1
      have hLP1 := hInv1.hLiveProps b info1 hfb hLv1
      refine { hLP0 with hRoot := ?_, hTreeVal := ?_, hValDone := ?_ }
      · cases hLP0.hRoot with
        | extOut _ _ h => exact .extOut _ _ h | extIn _ _ h => exact .extIn _ _ h | constBuf _ _ h => exact .constBuf _ _ h
        | internal rb rInfo0 id hIR0 =>
          obtain ⟨rInfo1, hLvR1⟩ := hEnt.live_of_par hIR0.live_root
          obtain ⟨_, _, _, _, _, _, hR1El, hR1Sg, _, _, _, _⟩ := hEnt.hLiveSameBase info0.rootSym rInfo0 rInfo1 hIR0.live_root hLvR1
          cases hLP1.hRoot with
          | internal _ rInfo1' id1 hIR1 =>
            have h1 := hIR1.live_root; rw [hRS, hLvR1, Option.some.injEq] at h1; subst rInfo1'
            have h2 : id1 = id := by have := hIR1.rootBacking_eq.symm.trans (hRB.trans hIR0.rootBacking_eq); cases this; rfl
            subst id1; obtain ⟨a, hg, hal, had, hel, hsg⟩ := hIR1.alloc_alive
            exact .internal rb rInfo0 id { hIR0 with id_lt := hIR1.id_lt, alloc_alive := ⟨a, hg, hal, had.trans hDims, hel.trans hR1El, hsg.trans hR1Sg⟩ }
          | extOut _ _ h => exact absurd (List.mem_of_getElem? (hRS ▸ h.output_at)) (((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hIR0.findBuffer).2 ▸ hIR0.isInternal.notOutput)
          | extIn _ _ h => exact absurd (List.mem_of_getElem? (hRS ▸ h.input_at)) (((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hIR0.findBuffer).2 ▸ hIR0.isInternal.notInput)
          | constBuf rb1 _ h => have h1 := h.findBuffer; rw [hRS, hIR0.findBuffer, Option.some.injEq] at h1; subst rb1; have := hIR0.isInternal.notConst; simp [h.constant_eq] at this
      · intro mb mbRoot hmb hmbR; have hTV1 := hLP1.hTreeVal mb mbRoot hmb (hRS.symm ▸ hmbR)
        exact ⟨fun h1 h2 h3 c hc => hTR ▸ hTV1.mut_notFwdPad h1 (hRS ▸ h2) (hRS ▸ h3) c (hFull.symm ▸ hc),
          fun h1 h2 h3 c => hFull ▸ hTV1.extRo_all h1 (hRS ▸ h2) h3 c,
          fun h1 h2 b0 e0 hb0 he0 c hc => hFull ▸ hTV1.extRo_box0 h1 (hRS ▸ h2) b0 e0 hb0 he0 c hc,
          fun p tr hPO hF hP => let ⟨rI1, hLR1, hEq1⟩ := hTV1.fwdPad p tr hPO hF hP; let ⟨rI0, hPLR⟩ := hEnt.par_of_live (hRS ▸ hLR1)
            let hRF := (hEnt.hLiveSameBase info0.rootSym rI0 rI1 hPLR (hRS ▸ hLR1)).2.2.2.2.2.2.2.2.2.1
            ⟨rI0, hPLR, fun c hcF hcR => hTR ▸ hEq1 c (hFull.symm ▸ hcF) (hTR.symm ▸ hRF.symm ▸ hcR)⟩⟩
      · intro mb hmb; have hVD1 := hLP1.hValDone mb hmb
        exact ⟨fun h1 h2 h3 h4 c hc => hFull ▸ hVD1.unfolded_cell (hRS ▸ h1) (hRS ▸ h2) (hRS ▸ h3) (hRS ▸ h4) c (hFull.symm ▸ hc),
          fun c hc hd => hFull ▸ hVD1.done_cell c (hFull.symm ▸ hc) hd⟩ }

/-- Exact bidirectional unfolding of `(crops.foldr (fun (buf, dim) acc => .cropDim buf buf dim tile acc) body)`
    under `EnterLoopInv`, plus an `EvalStmtValid` lift for completeness. -/
theorem loopCrops_enter_iff {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis}
    (hFind : ctx.ap.findScope? r = some sa) {i step : Int} {body : Stmt} :
    ∀ (crops : List (Var × Nat)) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ p ∈ crops, p ∈ ctx.ap.resolved.loopCrops r) → (crops.map Prod.fst).Nodup → (∀ p ∈ crops, p.1 ∉ cropped) →
      EnterLoopInv ctx r i step parEnv env parLive live done st cropped →
      ∃ env' live', EnterLoopInv ctx r i step parEnv env' parLive live' done st (crops.map Prod.fst ++ cropped) ∧
        (∀ out : EvalOutcome, EvalStmt ctx.rtEnv env st (crops.foldr (fun (buf, dim) acc =>
            .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) body) out ↔
          EvalStmt ctx.rtEnv env' st body out) ∧
        (∀ out : EvalOutcome, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env' st body out →
          EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (crops.foldr (fun (buf, dim) acc =>
            .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) body) out)
  | [], _, env, _, live, _, _, _, _, _, _, hEnt => ⟨env, live, by simpa using hEnt, fun _ => Iff.rfl, fun _ h => h⟩
  | (_, _) :: rest, _, env, _, _, _, st, _, hSub, hNd, hNotIn, hEnt => by
    obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hEnt.hr1 hEnt.hrLt hFind
    obtain ⟨_, _, hLk, hEnt1⟩ := hEnt.cropDimStep hFind (hSub _ List.mem_cons_self) (hNotIn _ List.mem_cons_self)
    have hTileEv : ∀ defIv, evalIntervalExprWithDefault ctx.rtEnv.exprFns (fun _ => true) env st
        ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ defIv = .ok (⟨i, i + step - 1⟩, st) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalTileInterval_ok hScV.step_safe.1 (hScV.loopVar_eq.symm ▸ hEnt.hLV) (hEnt.hStep sa hFind).1).1
    obtain ⟨env', live', hEnt', hIffRest, hValRest⟩ := loopCrops_enter_iff hFind rest
      (fun p hp => hSub p (List.mem_cons_of_mem _ hp)) (List.nodup_cons.mp hNd).2 (notIn_cons_of_nodup hNd hNotIn) hEnt1
    refine ⟨env', live', hEnt'.congr_cropped fun _ => by simp [or_left_comm],
      fun out => ⟨fun hEv => by cases hEv with | cropDim hLk' hEvIv hBody =>
        rw [hLk] at hLk'; rw [hTileEv _] at hEvIv; peel_monad at hLk' hEvIv; rcases hEvIv with ⟨rfl, rfl⟩; subst hLk'; exact (hIffRest out).mp hBody,
      fun hEv => EvalStmt.cropDim hLk (hTileEv _) ((hIffRest out).mpr hEv)⟩, fun out hEv => EvalStmtValid.cropDim hLk (hTileEv _) (hValRest out hEv)⟩

/-- Soundness of `emitLoopCrops ctx.al` fold over any `nodes` subset of `loopCropNodes ap r`. -/
theorem emitLoopCrops_enter_sound {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis}
    (hFind : ctx.ap.findScope? r = some sa) {body : Stmt} :
    ∀ (nodes : List BufferNode) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var} {out : EvalOutcome},
      (∀ n ∈ nodes, n ∈ loopCropNodes ctx.ap r) → (nodes.map (·.sym)).Nodup → (∀ n ∈ nodes, n.sym ∉ cropped) →
      EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped →
      EvalStmt ctx.rtEnv env st (nodes.foldr (fun n acc => if ctx.al.isExtReadOnlyRoot n.sym then acc
        else match ctx.fp.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body) out →
      ∃ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) ∧
        EvalStmt ctx.rtEnv env' st body out :=
  fun nodes _ _ _ _ _ _ _ _ hSub hNd hNotIn hEnt hEv => (emitLoopCrops_enter_core hFind nodes hSub hNd hNotIn hEnt).1 hEv

/-- Completeness of `emitLoopCrops ctx.al` fold over any `nodes` subset of `loopCropNodes ap r`
    (returning `EvalStmtValid` for `aliasInPlace_complete`). -/
theorem emitLoopCrops_enter_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa) {body : Stmt} :
    ∀ (nodes : List BufferNode) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ n ∈ nodes, n ∈ loopCropNodes ctx.ap r) → (nodes.map (·.sym)).Nodup → (∀ n ∈ nodes, n.sym ∉ cropped) →
      EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped →
      ∃ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) ∧
        ∀ out : EvalOutcome, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env' st body out →
          EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (nodes.foldr (fun n acc => if ctx.al.isExtReadOnlyRoot n.sym then acc
            else match ctx.fp.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body) out :=
  fun nodes _ _ _ _ _ _ _ hSub hNd hNotIn hEnt => (emitLoopCrops_enter_core hFind nodes hSub hNd hNotIn hEnt).2 cctx

/-- Helper: `loopCropNodes ap r` has `Nodup` symbols and is disjoint from `(loopCrops r).map Prod.fst`,
    and together they cover every external output and live-at-parent internal buffer produced at/inside `r`. -/
theorem loopCropNodes_cover_props {ctx : SimCtx} {r : LoopRef} {parEnv : Env} {parLive : LiveMap}
    {done : DonePred} {st : RuntimeState} (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st) :
    ((loopCropNodes ctx.ap r).map (·.sym)).Nodup ∧
    (∀ n ∈ loopCropNodes ctx.ap r, n.sym ∉ (ctx.ap.resolved.loopCrops r).map Prod.fst) ∧
    (∀ v ∈ ctx.spec.outputs, (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      v ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ (ctx.ap.resolved.loopCrops r).map Prod.fst) ∧
    (∀ b, IsInternalBuf ctx.spec b → (parLive b.sym).isSome = true →
      (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      b.sym ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ (ctx.ap.resolved.loopCrops r).map Prod.fst) := by
  have hv := ctx.ha.resolved_valid; have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  refine ⟨ctx.ha.nodes_nodup.sublist (List.Sublist.map _ List.filter_sublist), fun n hn hIn => ?_, fun v hvOut ⟨f, hProd, hAncR⟩ => ?_, fun b hInt hParSome ⟨f, hProd, hAncR⟩ => ?_⟩
  · have hF := (List.mem_filter.mp hn).2; simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq] at hF
    obtain ⟨q, hq, hqEq⟩ := List.mem_map.mp hIn; exact hF.1.1.2 q hq hqEq
  · obtain ⟨hfMem, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    obtain ⟨_, d, hd⟩ := hv.escaping_tiled r hr1 hrLt f hfMem hAncR o ho (Or.inl (hoEq ▸ hvOut))
    exact List.mem_append_right _ (List.mem_map.mpr ⟨(o.buffer, d), hd, hoEq⟩)
  · by_cases hTiled : b.sym ∈ (ctx.ap.resolved.loopCrops r).map Prod.fst; · exact List.mem_append_right _ hTiled
    apply List.mem_append_left
    obtain ⟨n, hfn, hNV⟩ := ctx.ha.nodes_complete b hInt.mem; obtain ⟨info0, hPL⟩ := Option.isSome_iff_exists.mp hParSome
    obtain ⟨_, _, _, hStPar⟩ := hInvPar.hLiveSound b.sym info0 hPL
    refine List.mem_map.mpr ⟨n, List.mem_filter.mpr ⟨((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1, ?_⟩, hNV.sym_eq⟩
    have hCompLt := (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
    have hnc : n.isConstant = false := by rw [hNV.isConstant_eq]; cases hcb : b.constant <;> [rfl; (have := hInt.notConst; simp [hcb] at this)]
    simp only [ctx.ha.spec_eq, hNV.isInput_eq.trans (decide_eq_false hInt.notInput), hNV.isOutput_eq.trans (decide_eq_false hInt.notOutput), hnc,
      (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mpr (hNV.storeAt_eq.symm ▸ hStPar), hNV.sym_eq, hProd,
      (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mpr hAncR, Bool.not_false, Bool.true_and, Bool.and_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq]
    exact fun p hp hEq => hTiled (List.mem_map.mpr ⟨p, hp, hEq⟩)

/-- Helper: `scopeOwnedNodes ap r` has `Nodup` symbols and covers every internal buffer stored at `r`. -/
theorem scopeOwnedNodes_props {ctx : SimCtx} {r : LoopRef} :
    ((scopeOwnedNodes ctx.ap r).map (·.sym)).Nodup ∧
    ∀ b, IsInternalBuf ctx.spec b → ctx.ap.resolved.storeAt b.sym = r → ∃ n ∈ scopeOwnedNodes ctx.ap r, n.sym = b.sym := by
  refine ⟨ctx.ha.nodes_nodup.sublist (List.Sublist.map _ List.filter_sublist), fun b hInt hStEq => ?_⟩
  obtain ⟨n, hfn, hNV⟩ := ctx.ha.nodes_complete b hInt.mem
  have hnc : n.isConstant = false := by rw [hNV.isConstant_eq]; cases hcb : b.constant <;> [rfl; (have := hInt.notConst; simp [hcb] at this)]
  refine ⟨n, List.mem_filter.mpr ⟨((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1, ?_⟩, hNV.sym_eq⟩
  simp [ctx.ha.spec_eq, hNV.isInput_eq.trans (decide_eq_false hInt.notInput), hNV.isOutput_eq.trans (decide_eq_false hInt.notOutput), hnc, hNV.sym_eq, hInt.hasProducer, hNV.storeAt_eq, hStEq]

/-- Helper: splitting `loopIters iv step = some (pref ++ i :: rest)` for `0 < step` gives
    exact arithmetic relations for the current iteration `i`, all earlier iterations `i' ∈ pref`,
    and the immediately preceding iteration `iPrev`. -/
theorem loopIters_split_props {iv : Interval} {step : Int} {iters pref rest : List Int} {i : Int}
    (hstep : 0 < step) (hIters : loopIters iv step = some iters) (hSplit : iters = pref ++ i :: rest) :
    i = iv.min + (pref.length : Int) * step ∧ iv.min ≤ i ∧
    (∀ i' ∈ pref, i' + step - 1 < i) ∧ (∀ pref' iPrev, pref = pref' ++ [iPrev] → iPrev = i - step) := by
  unfold loopIters at hIters; simp only [show (step == 0) = false by simp [show step ≠ 0 by omega], hstep, ↓reduceIte, Bool.false_eq_true] at hIters
  split at hIters
  · simp only [Option.some.injEq] at hIters
    have hGetAt : ∀ k < iters.length, iters[k]? = some (iv.min + (k : Int) * step) := fun k hk => by
      rw [← hIters, List.getElem?_map, List.getElem?_range (by rw [← hIters] at hk; simpa using hk)]; rfl
    have hPrefLt : pref.length < iters.length := by rw [hSplit]; simp
    have hIEq : i = iv.min + (pref.length : Int) * step := Option.some.inj ((by rw [hSplit]; simp : iters[pref.length]? = some i).symm.trans (hGetAt pref.length hPrefLt))
    have hNonneg : 0 ≤ (pref.length : Int) * step := Int.mul_nonneg (Int.natCast_nonneg _) (by omega)
    refine ⟨hIEq, by omega, fun i' hi' => ?_, fun pref' iPrev hEqP => ?_⟩
    · obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hi'
      have hI'Eq : pref[k] = iv.min + (k : Int) * step := Option.some.inj ((by rw [hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk] : iters[k]? = some pref[k]).symm.trans (hGetAt k (Nat.lt_trans hk hPrefLt)))
      have hMulLe := Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hk : ((k + 1 : Nat) : Int) ≤ (pref.length : Int)) (show 0 ≤ step by omega)
      have : (k : Int) * step + step = ((k + 1 : Nat) : Int) * step := by push_cast; rw [Int.add_mul, Int.one_mul]
      omega
    · have hLenP : pref.length = pref'.length + 1 := by rw [hEqP]; simp
      have hPrevEq : iPrev = iv.min + (pref'.length : Int) * step := Option.some.inj ((by rw [hSplit, hEqP, List.append_assoc]; simp : iters[pref'.length]? = some iPrev).symm.trans (hGetAt pref'.length (by omega)))
      have : (pref.length : Int) * step = (pref'.length : Int) * step + step := by rw [hLenP]; push_cast; rw [Int.add_mul, Int.one_mul]
      omega
  · simp only [Option.some.injEq] at hIters; rw [← hIters] at hSplit; have := congrArg List.length hSplit; simp at this

/-- Helper: `foldCoord` with `CoordMap.identity` equals `foldCoord` directly. -/
theorem foldCoord_toAllocCoord_identity {b : BufferVal} {allocDims : List DimVal}
    (hLen : allocDims.length = b.dims.length) (hCM : b.coordMap = CoordMap.identity b.dims.length) (c : Coord) :
    foldCoord allocDims (b.toAllocCoord c) = foldCoord allocDims c := by
  have hEval : (CoordMap.identity b.dims.length).eval c = canonCoord b.dims.length c :=
    List.ext_getElem (by simp [CoordMap.identity, CoordMap.eval, canonCoord]) fun _ _ _ => by simp [CoordMap.identity, CoordMap.eval, canonCoord, AxisExpr.eval, AxisExpr.var]
  refine List.map_congr_left fun p hp => ?_
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp; rw [List.getElem_zipIdx] at hgk; rw [← hgk]; simp only [Nat.zero_add]
  rw [show (b.toAllocCoord c).getD k 0 = c.getD k 0 by rw [BufferVal.toAllocCoord, hCM, hEval, canonCoord_getD (by simp at hk; omega)]]

/-- Helper: a buffer in `loopCrops r` whose alias tree root is ring-folded must be an unaliased root. -/
theorem folded_loopCropped_is_unaliased {ctx : SimCtx} {r : LoopRef} {v : Var} {d : Nat}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hdCrop : (v, d) ∈ ctx.ap.resolved.loopCrops r) (hFold : hasAnyFold ctx.fp (ctx.al.forest.findRoot v) = true) :
    ctx.al.forest.parentOf? v = none ∧ ctx.al.forest.findRoot v = v := by
  have hLcTrue : isLoopCroppedAnywhere ctx.ap v = true := by
    unfold isLoopCroppedAnywhere; rw [ctx.ha.spec_eq]
    exact List.any_eq_true.mpr ⟨r - 1, List.mem_range.mpr (Nat.sub_lt_sub_right hr1 hrLt), by rw [Nat.sub_add_cancel hr1]; exact List.any_eq_true.mpr ⟨(v, d), hdCrop, by simp⟩⟩
  have hParNone : ctx.al.forest.parentOf? v = none := by
    cases hP : ctx.al.forest.parentOf? v with | none => rfl | some pr =>
    exfalso; have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP
    obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := (ctx.hal.edges_valid v pr.1 pr.2 hMem).unpack
    have hFoldP : hasAnyFold ctx.fp (ctx.al.forest.findRoot pr.1) = true := (ctx.hal.acyclic v pr.1 pr.2 hMem).2 ▸ hFold
    unfold hasAnyFold at hFoldP; cases hBf : ctx.fp.findBufFold? (ctx.al.forest.findRoot pr.1) with | none => simp [hBf] at hFoldP | some bf =>
    simp only [hBf] at hFoldP
    obtain ⟨rb, hrbM, hrbSym⟩ := List.mem_map.mp (ctx.hf.bufFolds_map ▸ List.mem_map.mpr ⟨bf, List.mem_of_find?_eq_some hBf, beq_iff_eq.mp (by simpa using List.find?_some hBf)⟩)
    obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM
    have hNotExt : ¬ (rb.sym ∈ ctx.spec.inputs ∨ rb.sym ∈ ctx.spec.outputs ∨ rb.constant.isSome = true) := fun h => by
      obtain ⟨fi?, hfiM, hfiS⟩ := List.any_eq_true.mp hFoldP; obtain ⟨d0, hd0, hgd0⟩ := List.getElem_of_mem hfiM; obtain ⟨fi0, rfl⟩ := Option.isSome_iff_exists.mp hfiS
      exact (ctx.hf.bufFoldValid hrbM (hrbSym ▸ hBf)).extOrConst_noFold h d0 fi0 (by rw [List.getElem?_eq_getElem hd0, hgd0])
    have hLcFalse := (ep.mutRootProps rn (hrbSym ▸ hRnF) (hRnV.isInput_eq.trans (decide_eq_false fun hIn => hNotExt (Or.inl hIn)))
      (by rw [hRnV.isConstant_eq]; cases h0 : rb.constant <;> [rfl; exact absurd (Or.inr (Or.inr (by simp [h0]))) hNotExt])).foldOrSlide_notLoopCropped
      (Or.inl (by unfold hasAnyFoldOrSlide; rw [hBf]; simp [hFoldP]))
    rw [hLcTrue] at hLcFalse; cases hLcFalse
  exact ⟨hParNone, findRoot_of_parentOf?_none hParNone⟩

/-- Helper: verify the `scopeOwnedNodes_sound`/`_complete` preconditions for `sortNodesByAliasDepth`. -/
theorem ownedSorted_preconditions {ctx : SimCtx} {r : LoopRef} {live_r : LiveMap} {st_r : RuntimeState}
    (hrLt : r < ctx.spec.loops.size) (hLBSR : LiveBeforeScope ctx r live_r) :
    let ownedSorted := sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)
    (∀ n ∈ ownedSorted, n ∈ scopeOwnedNodes ctx.ap r) ∧ (ownedSorted.map (·.sym)).Nodup ∧
    (∀ n ∈ ownedSorted, live_r n.sym = none) ∧
    (∀ l₁ l₂ ch pa tr, ownedSorted = l₁ ++ ch :: l₂ → pa ∈ l₂ → (ch.sym, pa.sym, tr) ∈ ctx.al.forest.parentOf → False) ∧
    (∀ m ∈ ownedSorted, ∀ p tr, (m.sym, p, tr) ∈ ctx.al.forest.parentOf →
      ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = p → (live_r p).isSome = true ∨ p ∈ ownedSorted.map (·.sym)) ∧
    (∀ id : AllocId, st_r.heap.allocs.length ≤ id.id → ∀ a, st_r.heap.get? id = some a → ∀ key, a.cells key = none) ∧
    (∀ v, (∃ n0, ctx.ap.findNode? v = some n0 ∧ n0.storeAt = r) →
      ∀ info, live_r v = some info → ∀ id, info.rootBacking = .alloc id → ctx.al.forest.parentOf? v = none → st_r.heap.allocs.length ≤ id.id) ∧
    (∀ live_f : LiveMap, (∀ v, v ∉ ownedSorted.map (·.sym) → live_f v = live_r v) →
      (∀ n ∈ ownedSorted, (live_f n.sym).isSome = true) → LiveComplete ctx r live_f) := by
  have hPerm := sortNodesByAliasDepth_perm ctx.al.forest (scopeOwnedNodes ctx.ap r); obtain ⟨hOwnedNd, hOwnedCov⟩ := scopeOwnedNodes_props (ctx := ctx) (r := r)
  refine ⟨fun _ hn => hPerm.subset hn, (hPerm.map (·.sym)).nodup_iff.mpr hOwnedNd,
    fun n hn => let ⟨_, _, hbSym, hStEq, _⟩ := mem_scopeOwnedNodes_props hrLt (hPerm.subset hn); hbSym ▸ hLBSR.2 n.expr (hbSym ▸ hStEq),
    fun _ _ _ _ _ hSp hM hE => sortNodesByAliasDepth_parent_before_child (fun c p tr h => (ctx.hal.acyclic c p tr h).1) hSp hM hE,
    fun m hm p tr hEdge pb hIntP hpEq => ?_, fun id hge a hg _ => (by have := (List.getElem?_eq_some_iff.mp hg).1; omega),
    fun v ⟨n0, hfn0, hSt0⟩ info hLv0 _ _ _ => (by have hB0 := findNode?_basic ctx.hf hfn0; have hN := hLBSR.2 n0.expr (by rw [hB0.expr_sym_eq, ← hB0.storeAt_eq, hSt0]); rw [hB0.expr_sym_eq, hLv0] at hN; cases hN),
    fun live_f hLvOut hLvIn b hInt hStAnc => ?_⟩
  · obtain ⟨hnMem, _, hbSym, hStEq, _⟩ := mem_scopeOwnedNodes_props hrLt (hPerm.subset hm)
    obtain ⟨ch, _, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid m.sym p tr hEdge).unpack
    have hfnM : ctx.ap.findNode? m.sym = some m := (findNode?_eq_some_iff ctx.ha.nodes_nodup).mpr ⟨hnMem, rfl⟩; rw [hfnM, Option.some.injEq] at hChF; subst ch
    have hStPAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt pb.sym) r := by
      have hStM : m.storeAt = r := (findNode?_basic ctx.hf hfnM).storeAt_eq.trans (hbSym ▸ hStEq); rw [hpEq, ← (findNode?_basic ctx.hf hPaF).storeAt_eq, ← hStM]; exact ep.storeAt_anc
    by_cases hStEqP : ctx.ap.resolved.storeAt pb.sym = r
    · obtain ⟨np, hnp, hnpSym⟩ := hOwnedCov pb hIntP hStEqP; exact Or.inr (List.mem_map.mpr ⟨np, hPerm.symm.subset hnp, hnpSym.trans hpEq⟩)
    · exact Or.inl (hpEq ▸ hLBSR.1 pb hIntP hStEqP hStPAnc)
  · by_cases hStEq : ctx.ap.resolved.storeAt b.sym = r
    · obtain ⟨n, hn, hnSym⟩ := hOwnedCov b hInt hStEq; exact hnSym ▸ hLvIn n (hPerm.symm.subset hn)
    · rw [hLvOut b.sym fun hm => let ⟨n, hn, hnSym⟩ := List.mem_map.mp hm; hStEq (hnSym ▸ (mem_scopeOwnedNodes_props hrLt (hPerm.subset hn)).2.2.2.1)]; exact hLBSR.1 b hInt hStEq hStAnc

/-! ### Private `makeLoop_spec` Helpers -/

private abbrev scopeBody1 (al : AliasedPipeline) (fuel : Nat) (r : LoopRef) : Stmt :=
  (sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al)
    (Stmt.mkBlock ((al.ap.resolved.scopeItems r).map fun item => match item with
      | .directFunc fid => match al.ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
      | .childLoop childRef => makeLoop al fuel childRef))
private abbrev IterTiledDone (ctx : SimCtx) (r : LoopRef) (loopEnv : Env) (step : Int) (pref : List Int) (curDone : DonePred) : Prop :=
  ∀ i' ∈ pref, ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) →
    ∀ o ∈ f.outputs, IsMutableRoot ctx o.buffer → EscapesScope ctx r o.buffer → ∀ d, (o.buffer, d) ∈ ctx.ap.resolved.loopCrops r →
      ∀ parBox eParBox, ctx.fp.curBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some parBox → evalPureBox ctx.opEnv.exprFns loopEnv parBox = .ok eParBox →
        ∀ c : Coord, MathBuf.CoordInOptBox eParBox c → i' ≤ c.getD d 0 → c.getD d 0 ≤ i' + step - 1 → curDone o.buffer c
private abbrev IterSlidePrev (ctx : SimCtx) (r : LoopRef) (sa : ScopeAnalysis) (loopEnv : Env) (pref : List Int) (curDone : DonePred) : Prop :=
  ∀ pref' iPrev, pref = pref' ++ [iPrev] → ∀ b ∈ ctx.spec.buffers, ∀ si, ctx.fp.slideInfoOf b.sym = some si → si.loopRef = r →
    ∀ rawB eRawPrev, ctx.fp.rawBoundsAt r b.sym = some rawB → evalPureBox ctx.opEnv.exprFns (loopEnv.set sa.loopVar (.int iPrev)) rawB = .ok eRawPrev →
      ∀ c : Coord, MathBuf.CoordInOptBox eRawPrev c → curDone b.sym c
private abbrev ChildLoopHyp (ctx : SimCtx) (fuel : Nat) (r : LoopRef) : Prop :=
  ∀ c, 1 ≤ c → c < ctx.spec.loops.size → ctx.spec.loops.parentOf c = r → ∀ env' live' done' st',
    SimInv ctx r env' live' done' st' → LiveComplete ctx r live' → ScopePreDone ctx c env' done' [] →
    StmtSpec ctx env' st' (makeLoop ctx.al fuel c) (fun st'' => ∃ done'',
      SimInv ctx r env' live' done'' st'' ∧ ChildLoopPostDone ctx r c live' env' done' done'' ∧ st'.heap.allocs.length ≤ st''.heap.allocs.length)

section MakeLoopHelpers

variable {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {i step : Int}
  {env loopEnv envR : Env} {live liveR : LiveMap} {done curDone done1 : DonePred} {st curSt : RuntimeState}
  {cropped : List Var} {pref : List Int}

private theorem stmtSpec_stepCheck {body : Stmt} {Post : RuntimeState → Prop}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hFind : ctx.ap.findScope? r = some sa)
    (hStepPosC : CompleteCtx ctx → ∃ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step ∧ 0 < step)
    (hBody : (∀ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → 0 < step) → StmtSpec ctx env st body Post) :
    StmtSpec ctx env st (if isStaticPosConst sa.step then body else Stmt.mkBlock [.check (.lt (.const 0) sa.step), body]) Post := by
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
  by_cases hStat : isStaticPosConst sa.step = true
  · simp only [hStat, ↓reduceIte]; exact hBody fun step hEvS => by cases hSE : sa.step <;> simp_all [isStaticPosConst, evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
  · simp only [hStat, Bool.false_eq_true, ↓reduceIte]
    have hPureC : isPureExpr (.lt (.const 0) sa.step) = true := by simp [Expr.lt, isPureExpr, hScV.step_safe.1]
    have hLtPure : ∀ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → evalPureExpr ctx.opEnv.exprFns env (.lt (.const 0) sa.step) = .ok (.int (ofBool (decide (0 < step)))) :=
      fun step hEvS => evalPureInt_eq_ok_iff.mp <| by simpa [Expr.lt, evalIntBinOp] using evalPureInt_binOp (op := .lt) hScV.step_safe.1 (show evalPureInt ctx.opEnv.exprFns env (.const 0) = .ok 0 by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]) hEvS
    refine StmtSpec.seq (Mid := fun st1 => st1 = st ∧ ∀ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → 0 < step)
      ⟨fun st1 hEv => by cases hEv with | check_pass hEvC hTr =>
          obtain ⟨hPureEv, rfl⟩ := (evalExpr_of_pure_ok_iff hPureC).mp hEvC
          exact ⟨rfl, fun step hEvS => by rw [ctx.hRef.exprFns_eq, hLtPure step hEvS, Except.ok.injEq] at hPureEv; subst hPureEv; simpa [evalExpr_ofBool_truthy] using hTr⟩,
       fun cctx => let ⟨step, hEvS, hPos⟩ := hStepPosC cctx
        ⟨st, EvalStmtValid.check_ok (by rw [ctx.hRef.exprFns_eq]; exact (evalExpr_of_pure_ok_iff hPureC).mpr ⟨hLtPure step hEvS, rfl⟩) (by simp [evalExpr_ofBool_truthy, hPos])⟩⟩
      fun st1 ⟨hEq, hPos⟩ => hEq ▸ hBody hPos

private theorem makeLoop_body1_spec_of_child (fuel : Nat) (hrLt : r < ctx.spec.loops.size)
    (hInv : SimInv ctx r env live done st) (hLBS : LiveBeforeScope ctx r live)
    (hPre : ScopePreDone ctx r env done []) (hSlide : SlideCarryInv ctx r env done []) (hChild : ChildLoopHyp ctx fuel r) :
    StmtSpec ctx env st (scopeBody1 ctx.al fuel r)
      (fun st' => ∃ done', SimInv ctx r env live done' st' ∧ ScopePostDone ctx r live env done done' ∧ st.heap.allocs.length ≤ st'.heap.allocs.length) := by
  let itemFn : ScopeItem → Stmt := fun item => match item with
    | .directFunc fid => match ctx.ap.findSanFunc? fid with | some sf => emitFunc ctx.al sf | none => .nop
    | .childLoop childRef => makeLoop ctx.al fuel childRef
  obtain ⟨hSub, hNd, hNone, hOrd, hParAvail, hNewEmpty, hOwnedNew, hMkLC⟩ := ownedSorted_preconditions (ctx := ctx) (st_r := st) hrLt hLBS
  refine scopeOwnedNodes_spec (sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r))
    hSub hNd hNone hOrd hParAvail (Nat.le_refl _) hNewEmpty hOwnedNew hInv hPre hSlide
    fun env_f live_f done_in st_in hInvF hPreF hSlideF _ hLvOut hLvIn _ _ => ?_
  have hLCF := hMkLC live_f hLvOut hLvIn
  let Inv : List Stmt → RuntimeState → Prop := fun stmts curSt =>
    ∃ pref suff curDone, stmts = suff.map itemFn ∧ ctx.ap.resolved.scopeItems r = pref ++ suff ∧ SimInv ctx r env_f live_f curDone curSt ∧
      ScopePreDone ctx r env_f curDone pref ∧ SlideCarryInv ctx r env_f curDone pref ∧ DonePreserved ctx r live_f done_in curDone ∧ st_in.heap.allocs.length ≤ curSt.heap.allocs.length
  refine (StmtSpec.listBlock Inv ⟨[], ctx.ap.resolved.scopeItems r, done_in, rfl, rfl, hInvF, hPreF, hSlideF, DonePreserved.refl .., Nat.le_refl _⟩
    fun s rest curSt ⟨pref, suff, curDone, hMapEq, hSplit, hInvC, hPreC, hSlideC, hPres, hLen⟩ => ?_).conseq
    fun st_out ⟨pref, suff, curDone, hNil, hSplit, hInvC, hPreC, _, hPres, hLen⟩ => by
      cases suff with | cons _ _ => simp at hNil | nil => rw [List.append_nil] at hSplit; exact ⟨curDone, hInvC, (hSplit ▸ hPreC).to_scopePostDone hrLt hPres, hLen⟩
  cases suff with | nil => simp at hMapEq | cons it restItems =>
  simp only [List.map_cons, List.cons.injEq] at hMapEq; rcases hMapEq with ⟨rfl, rfl⟩
  have hItSnd := ctx.ha.resolved_valid.scopeItems_sound r hrLt it (by rw [hSplit]; simp)
  cases it with
  | directFunc fid =>
    obtain ⟨⟨f, hfMem, rfl⟩, hCompF⟩ := hItSnd; obtain ⟨sf, hFindSf, hOrigEq⟩ := ctx.ha.sanFuncs_complete f hfMem; simp only [itemFn, hFindSf]
    refine (emitFunc_spec hInvC hLCF (List.mem_of_find?_eq_some hFindSf) (hOrigEq.symm ▸ hCompF)
      (hOrigEq.symm ▸ hPreC.to_preFuncInputsDone hrLt hfMem hSplit)).conseq fun st1 ⟨done1, hInv1, hPost1, hLen1⟩ => ?_
    obtain ⟨hPre1, hSlide1⟩ := hPreC.step_directFunc hInvC hLCF hfMem hSplit hSlideC (hOrigEq ▸ hPost1)
    exact ⟨pref ++ [.directFunc f.id], restItems, done1, rfl, by rw [hSplit]; simp, hInv1, hPre1, hSlide1, hPres.trans hPost1.preserved, Nat.le_trans hLen hLen1⟩
  | childLoop c =>
    obtain ⟨hc1, hcLt, hParC⟩ := hItSnd
    refine (hChild c hc1 hcLt hParC env_f live_f curDone curSt hInvC hLCF (hPreC.to_childLoop hrLt hc1 hcLt hParC hSplit fun _ _ => rfl)).conseq fun st1 ⟨done1, hInv1, hPost1, hLen1⟩ => ?_
    obtain ⟨hPre1, hSlide1⟩ := hPreC.step_childLoop hInvC hLCF hc1 hcLt hParC hSplit hSlideC hPost1
    have hPresC : DonePreserved ctx r live_f curDone done1 := DonePreserved.lift_parent (LoopNest.Ancestor.step (Nat.ne_of_gt hc1) (hParC.symm ▸ LoopNest.Ancestor.refl r))
      (fun _ => rfl) (fun _ _ _ h1 h2 => by rw [h1, Option.some.injEq] at h2; subst h2; exact ⟨rfl, rfl, fun _ h => h⟩) hPost1.1
    exact ⟨pref ++ [.childLoop c], restItems, done1, rfl, by rw [hSplit]; simp, hInv1, hPre1, hSlide1, hPres.trans hPresC, Nat.le_trans hLen hLen1⟩

private theorem enterLoop_scopePreDone (hrLt : r < ctx.spec.loops.size) (hInvIn : SimInv ctx (ctx.spec.loops.parentOf r) env live done st)
    (hPreIn : ScopePreDone ctx r env done []) (hPres : DonePreserved ctx r live done curDone)
    (hAgLoop : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → loopEnv w = env w)
    (hEntR : EnterLoopInv ctx r i step loopEnv envR live liveR curDone curSt cropped) : ScopePreDone ctx r envR curDone [] := by
  have hv := ctx.ha.resolved_valid
  have hPreC := hPreIn.preserve_done_nil hrLt (fun v info hLv => let ⟨b, hfb, _, _⟩ := hInvIn.hLiveSound v info hLv; ⟨b, hfb⟩)
    (fun v info hLv => let ⟨b, hfb, _, _⟩ := hInvIn.hLiveSound v info hLv; let hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      hbM.2 ▸ (hInvIn.hLiveProps b info (hbM.2 ▸ hfb) (hbM.2.symm ▸ hLv)).hRootSym) hPres
  refine ⟨fun _ _ _ _ _ hM => by simp at hM, fun a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE => ?_⟩
  obtain ⟨ob, eob, hOb, hEvOb, hD⟩ := hPreC.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f₁ hf₁ o ho; have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  have hAncPar := (LoopNest.Ancestor_parentOf_of_ne hne hAr).2
  exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_foldScope (scopeDoneBoundsAt_safe ctx.hf ha hboM.1 (hboM.2 ▸ hOb)) fun v hvA =>
    (hEntR.hAgPar v (okVarAtFoldScope_mono ctx.ha.spec_eq hAncPar hvA)).trans (hAgLoop v (okVarAtFoldScope_mono ctx.ha.spec_eq hAncPar hvA))).trans hEvOb, hD⟩

private theorem enterLoop_slideCarryInv {lbLo lbHi : Int} (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hEvLBLoop : evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi))
    (hEntR : EnterLoopInv ctx r i step loopEnv envR live liveR curDone curSt cropped)
    (hIEq : i = lbLo + (pref.length : Int) * step) (hLbLeI : lbLo ≤ i)
    (hPrevEq : ∀ pref' iPrev, pref = pref' ++ [iPrev] → iPrev = i - step) (hPrevRaw : IterSlidePrev ctx r sa loopEnv pref curDone) :
    SlideCarryInv ctx r envR curDone [] := by
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind; have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
  intro _ sa' sfi' lbLo' _ stepVal' i' hSa' hSfi' hEvLB' hEvStp' _ hLV'
  rw [hFind, Option.some.injEq] at hSa'; subst sa'; rw [hSfi, Option.some.injEq] at hSfi'; subst sfi'
  rw [show envR sa.loopVar = some (.int i) from hScV.loopVar_eq.symm ▸ hEntR.hLV, Option.some.injEq, RuntimeVal.int.injEq] at hLV'; subst i'
  rw [(hEntR.hStep sa hFind).1, Except.ok.injEq] at hEvStp'; subst stepVal'
  rw [(evalPureInterval_agreeOn_foldScope hSFV.loopBounds_safe hEntR.hAgPar).trans hEvLBLoop, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at hEvLB'; rcases hEvLB' with ⟨rfl, _⟩
  refine ⟨hLbLeI, fun hLbLt b hb si hSl hSiR _ rawB eRawPrev hRaw hEvPrev c hc => ?_⟩
  obtain ⟨pref', iPrev, hPrefEq⟩ : ∃ pref' iPrev, pref = pref' ++ [iPrev] := by
    cases hRev : pref.reverse with
    | nil => have := List.reverse_eq_nil_iff.mp hRev; subst this; simp at hIEq; omega
    | cons last revRest => exact ⟨revRest.reverse, last, by have := congrArg List.reverse hRev; simpa using this⟩
  obtain ⟨rawB', _, hRaw', _, _, _, hRawSafe, _, _⟩ := ctx.hf.bounds_complete r hrLt b hb; rw [hRaw, Option.some.injEq] at hRaw'; subst rawB'
  have hAgPrev : ∀ w, OkVarAtFoldScope ctx.fp r w → (loopEnv.set sa.loopVar (.int iPrev)) w = (envR.set sa.loopVar (.int (i - step))) w := fun w hw => by
    by_cases hEqLV : w = sa.loopVar <;> [(subst w; simp [Env.set, hPrevEq pref' iPrev hPrefEq]); (rw [Env.set_ne loopEnv _ hEqLV, Env.set_ne envR _ hEqLV]; exact (hEntR.hAgR w hw (hScV.loopVar_eq ▸ hEqLV)).symm)]
  exact hPrevRaw pref' iPrev hPrefEq b hb si hSl hSiR rawB eRawPrev hRaw ((evalPureBox_agreeOn_foldScope hRawSafe hAgPrev).trans hEvPrev) c hc

private theorem enterLoop_tiled_curBox_iff {f : Func} {o : FuncOutput} {bo : BufferExpr} {d : Nat}
    {parBox curBox : BoxExpr} {eParBox eCurBox : List (Option Int × Option Int)}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hEntR : EnterLoopInv ctx r i step loopEnv envR live liveR curDone curSt cropped)
    (hf : f ∈ ctx.spec.funcs) (ho : o ∈ f.outputs) (hfbo : ctx.spec.findBuffer? o.buffer = some bo) (hdCrop : (o.buffer, d) ∈ ctx.ap.resolved.loopCrops r)
    (hParB : ctx.fp.curBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some parBox) (hEvParB : evalPureBox ctx.opEnv.exprFns loopEnv parBox = .ok eParBox)
    (hCurB : ctx.fp.curBoundsAt r o.buffer = some curBox) (hEvCurB : evalPureBox ctx.opEnv.exprFns envR curBox = .ok eCurBox) (x : Coord) :
    MathBuf.CoordInOptBox eCurBox x ↔ MathBuf.CoordInOptBox eParBox x ∧ i ≤ x.getD d 0 ∧ x.getD d 0 ≤ i + step - 1 := by
  have hv := ctx.ha.resolved_valid; obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  obtain ⟨parRaw, parBox', hParRaw, hParB', _, _, _, hParSafe, hParBnd⟩ := ctx.hf.bounds_complete (ctx.spec.loops.parentOf r) hParLt bo hboM.1
  rw [hboM.2, hParB, Option.some.injEq] at hParB'; subst parBox'
  obtain ⟨rawBox, curBox', hRawB, hCurB', _⟩ := ctx.hf.bounds_complete r hrLt bo hboM.1; rw [hboM.2, hCurB, Option.some.injEq] at hCurB'; subst curBox'
  have hEvParR := (evalPureBox_agreeOn_foldScope hParSafe hEntR.hAgPar).trans hEvParB
  obtain ⟨_, piv, _, hpiv, _, hCurEq⟩ := (ctx.hf.bounds_rel_parent r hr1 hrLt sa sfi hFind hSfi bo hboM.1 parRaw parBox rawBox curBox hParRaw (hboM.2.symm ▸ hParB) hRawB (hboM.2.symm ▸ hCurB)).tiled_eq d (hboM.2.symm ▸ hdCrop)
  obtain ⟨oiP, hGetE, hEvPiv⟩ := (evalPureBox_getElem?_ok hEvParR).2 d piv hpiv
  have hPivBnd := List.all_eq_true.mp (hParBnd fun hin => let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bo.sym hin; hNoP f hf o ho hboM.2.symm).2 piv (List.mem_of_getElem? hpiv)
  obtain ⟨pLo, pHi, rfl⟩ : ∃ pLo pHi, oiP = (some pLo, some pHi) := by
    rcases piv with ⟨_ | _, _ | _⟩ <;> try (simp [isBoundedInterval] at hPivBnd; done)
    rcases oiP with ⟨_ | lo, _ | hi⟩ <;> [simp [evalPureInterval_iff, OptEndpointEval] at hEvPiv; simp [evalPureInterval_iff, OptEndpointEval] at hEvPiv; simp [evalPureInterval_iff, OptEndpointEval] at hEvPiv; exact ⟨lo, hi, rfl⟩]
  obtain ⟨hEvSet, hIffCur⟩ := evalPureBox_set_intersect hEvParR hpiv hGetE
    ⟨fun _ he => by simp at he; subst he; exact ⟨rfl, rfl, fun _ _ => trivial⟩, fun _ he => by simp at he; subst he; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hScV.step_safe.1], by simp [Expr.sub, Expr.add, exprHasNoBufField, hScV.step_safe.2.1], fun _ _ => trivial⟩⟩
    (evalTileInterval_ok (td := fun _ => true) (st := curSt) hScV.step_safe.1 (hScV.loopVar_eq.symm ▸ hEntR.hLV) (hEntR.hStep sa hFind).1).2
  rw [← hCurEq, hEvCurB, Except.ok.injEq] at hEvSet; rw [hEvSet]; exact hIffCur x

private theorem iterTiledDone_step (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hInvC : SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live curDone curSt) (hInvR : SimInv ctx r envR liveR curDone curSt)
    (hEntR : EnterLoopInv ctx r i step loopEnv envR live liveR curDone curSt cropped)
    (hPostR1 : ScopePostDone ctx r liveR envR curDone done1) (hPresStep : DonePreserved ctx r live curDone done1)
    (hPrefLtI : ∀ i' ∈ pref, i' + step - 1 < i) (hPrefDone : IterTiledDone ctx r loopEnv step pref curDone) :
    IterTiledDone ctx r loopEnv step (pref ++ [i]) done1 := by
  have hv := ctx.ha.resolved_valid
  intro i' hi' f hf hAf o ho hMutO hEsc d hdCrop parBox eParBox hParB hEvParB c hcPar hLoI hHiI
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho; have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  have hProdO : ctx.spec.findProducer? o.buffer = some f := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o, ho, rfl⟩
  have hAncParF := LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hAf
  rcases List.mem_append.mp hi' with hOldI | hEqI
  · have hCurD := hPrefDone i' hOldI f hf hAf o ho hMutO hEsc d hdCrop parBox eParBox hParB hEvParB c hcPar hLoI hHiI
    cases hLvO : live o.buffer with
    | none => exact hPresStep.nonLive o.buffer c hLvO hCurD
    | some infoPar =>
      obtain ⟨bo', hfb', hInt', _⟩ := hInvC.hLiveSound o.buffer infoPar hLvO; rw [hfbo, Option.some.injEq] at hfb'; subst bo'
      obtain ⟨infoR, hLvR⟩ := hEntR.live_of_par (hboM.2.symm ▸ hLvO)
      obtain ⟨hRSEq, _, hDimsEq, _, _, _, _, _, _, _, hSubCur, _⟩ := hEntR.hLiveSameBase bo.sym infoPar infoR (hboM.2.symm ▸ hLvO) hLvR
      cases hFold : hasAnyFold ctx.fp infoR.rootSym with
      | false => exact hboM.2 ▸ hPostR1.1.unfoldedOrOutside bo infoR (hboM.2 ▸ hfbo) hLvR (Or.inl hFold) c (hboM.2.symm ▸ hCurD)
      | true =>
        have hNotOut : o.buffer ∉ ctx.spec.outputs := hboM.2 ▸ hInt'.notOutput
        rcases hEsc with hOut | ⟨g, hg, hCons, hNotAncG⟩; · exact absurd hOut hNotOut
        have hLPPar := hInvC.hLiveProps bo infoPar (hboM.2 ▸ hfbo) (hboM.2.symm ▸ hLvO); have hLPR := hInvR.hLiveProps bo infoR (hboM.2 ▸ hfbo) hLvR
        have hSelfR : bo.sym = infoR.rootSym := by rw [hLPR.hRootSym, hboM.2, (folded_loopCropped_is_unaliased hr1 hrLt hdCrop (by rw [← hboM.2, ← hLPR.hRootSym]; exact hFold)).2]
        have hSelfPar : bo.sym = infoPar.rootSym := hSelfR.trans hRSEq
        have hNIPar : infoPar.rootSym ∉ ctx.spec.inputs := by rw [hLPPar.hRootSym, hboM.2]; exact hMutO.1
        have hNCPar : ∀ rb, ctx.spec.findBuffer? infoPar.rootSym = some rb → rb.constant.isNone = true := by rw [hLPPar.hRootSym, hboM.2]; exact hMutO.2
        obtain ⟨parBox0, eParBox0, hParB0, hEvParB0, hIffPar0, _⟩ := hLPPar.hCurDom ⟨f, hboM.2.symm ▸ hProdO, hAncParF⟩ hNIPar hNCPar
        rw [hboM.2, hParB, Option.some.injEq] at hParB0; subst parBox0; rw [hEvParB, Except.ok.injEq] at hEvParB0; subst eParBox0
        obtain ⟨curBoxR, eCurBoxR, hCurBR, hEvCurBR, hIffCurR, _⟩ := hLPR.hCurDom ⟨f, hboM.2.symm ▸ hProdO, hAf⟩ (by rw [hLPR.hRootSym, hboM.2]; exact hMutO.1) (by rw [hLPR.hRootSym, hboM.2]; exact hMutO.2)
        have hMutPar := hLPPar.hMutable hNIPar hNCPar
        have hDimLt : d < infoPar.curBuf.rank := by obtain ⟨_, b2, _, hfb2, hDL, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 o.buffer d hdCrop; rw [hfbo, Option.some.injEq] at hfb2; subst b2; exact hMutPar.cur_rank ▸ hDL
        have hAllocLenPar : infoPar.allocDims.length = infoPar.curBuf.dims.length := by
          cases hLPPar.hRoot with
          | internal rb _ _ hIR => have : rb = bo := Option.some.inj ((hSelfPar ▸ hIR.findBuffer).symm.trans (hboM.2 ▸ hfbo)); subst rb; exact (congrArg List.length hIR.sharedBuf_dims.symm).trans (hIR.sharedBuf_rank.trans hMutPar.cur_rank.symm)
          | extOut _ _ hOR => exact absurd (List.mem_of_getElem? (hboM.2 ▸ hSelfPar ▸ hOR.output_at)) hNotOut
          | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNIPar
          | constBuf rb _ hCR => have := hNCPar rb hCR.findBuffer; simp [hCR.constant_eq] at this
        have hCMPar : infoPar.curBuf.coordMap = CoordMap.identity infoPar.curBuf.dims.length := by change infoPar.curBuf.coordMap = CoordMap.identity infoPar.curBuf.rank; rw [hMutPar.cur_rank]; exact (hMutPar.self_root hSelfPar).2.1
        have hLtI := hPrefLtI i' hOldI
        exact hboM.2 ▸ hPostR1.1.rootDisjointSlot bo infoR (hboM.2 ▸ hfbo) hLvR hSelfR c (hboM.2.symm ▸ hCurD) fun cW hcW hFoldEq => by
          have hCWGeI := ((enterLoop_tiled_curBox_iff hr1 hrLt hFind hSfi hEntR hf ho hfbo hdCrop hParB hEvParB (hboM.2 ▸ hCurBR) hEvCurBR cW).mp ((hIffCurR cW).mp hcW)).2.1
          have hEqD := hInvC.live_curBuf_inj_of_escapes hr1 hrLt (hboM.2 ▸ hfbo) (hboM.2.symm ▸ hLvO) (hboM.2.symm ▸ hProdO) hAf hg (hboM.2.symm ▸ hCons) hNotAncG (hboM.2.symm ▸ hMutO) (Or.inl hSelfPar)
            c cW ((hIffPar0 c).mpr hcPar) (hSubCur cW hcW) (by rw [foldCoord_toAllocCoord_identity hAllocLenPar hCMPar c, foldCoord_toAllocCoord_identity hAllocLenPar hCMPar cW]; exact hDimsEq ▸ hFoldEq) d hDimLt
          omega
  · rw [List.mem_singleton] at hEqI; subst i'; obtain ⟨curBox, eCurBox, hCurB, hEvCurB, hD1⟩ := hPostR1.2.1 f hf hAf o ho hMutO hEsc
    exact hD1 c ((enterLoop_tiled_curBox_iff hr1 hrLt hFind hSfi hEntR hf ho hfbo hdCrop hParB hEvParB hCurB hEvCurB c).mpr ⟨hcPar, hLoI, hHiI⟩)

private theorem iterSlidePrev_step (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hFind : ctx.ap.findScope? r = some sa)
    (hEntR : EnterLoopInv ctx r i step loopEnv envR live liveR curDone curSt cropped) (hPostR1 : ScopePostDone ctx r liveR envR curDone done1) :
    IterSlidePrev ctx r sa loopEnv (pref ++ [i]) done1 := by
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
  intro pref' iPrev hEqP b hb si hSl hSiR rawB eRawPrev hRaw hEvPrev c hc
  have hIPrevEq : iPrev = i := (List.cons.inj (by simpa using congrArg List.reverse hEqP)).1.symm; subst iPrev
  obtain ⟨rawB', eRaw, hRaw', hEvRawR, hD1⟩ := hPostR1.2.2 b hb si hSl hSiR; rw [hRaw, Option.some.injEq] at hRaw'; subst rawB'
  obtain ⟨rawB'', _, hRaw'', _, _, _, hRawSafe, _, _⟩ := ctx.hf.bounds_complete r hrLt b hb; rw [hRaw, Option.some.injEq] at hRaw''; subst rawB''
  have hAgI : ∀ w, OkVarAtFoldScope ctx.fp r w → (loopEnv.set sa.loopVar (.int i)) w = envR w := fun w hw => by
    by_cases hEqLV : w = sa.loopVar <;> [(subst w; simp [Env.set, hScV.loopVar_eq.symm ▸ hEntR.hLV]); (rw [Env.set_ne loopEnv _ hEqLV]; exact (hEntR.hAgR w hw (hScV.loopVar_eq ▸ hEqLV)).symm)]
  exact hD1 c (Except.ok.inj (hEvPrev.symm.trans ((evalPureBox_agreeOn_foldScope hRawSafe hAgI).trans hEvRawR)) ▸ hc)

private theorem iterTiledDone_to_childPost {done' : DonePred} {iv : Interval} {iters : List Int}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hInvLoop : SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done st) (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live)
    (hAgLoop : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → loopEnv w = env w)
    (hEvLBLoop : evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some iv.min, some iv.max))
    (hStepPos : 0 < step) (hIters : loopIters iv step = some iters) (hAll : IterTiledDone ctx r loopEnv step iters done') :
    ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) → ∀ o ∈ f.outputs, IsMutableRoot ctx o.buffer → EscapesScope ctx r o.buffer →
      ∃ ob eob, ctx.fp.curBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧ ∀ c : Coord, MathBuf.CoordInOptBox eob c → done' o.buffer c := by
  have hv := ctx.ha.resolved_valid; have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  intro f hf hAf o ho hMutO hEsc
  obtain ⟨hStPar, d, hdCrop⟩ := hv.escaping_tiled r hr1 hrLt f hf hAf o ho hEsc
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho; have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  have hProdO : ctx.spec.findProducer? o.buffer = some f := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o, ho, rfl⟩
  have hAncParF := LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hAf
  obtain ⟨parBox, eParBox, hParB, hEvParBLoop⟩ : ∃ parBox eParBox, ctx.fp.curBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some parBox ∧ evalPureBox ctx.opEnv.exprFns loopEnv parBox = .ok eParBox := by
    by_cases hOutO : o.buffer ∈ ctx.spec.outputs
    · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOutO; have hjB : j < ctx.outBufs.length := by have := ctx.outBufs_len; omega
      obtain ⟨_, hEO⟩ := hInvLoop.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
      obtain ⟨pB, ePB, hPB, hEvPB, _⟩ := hEO.curDom ⟨f, hProdO, hAncParF⟩; exact ⟨pB, ePB, hPB, hEvPB⟩
    · have hIntO : IsInternalBuf ctx.spec bo := ⟨hboM.1, fun hin => let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bo.sym hin; hNoP f hf o ho hboM.2.symm, hboM.2.symm ▸ hOutO,
        by cases hcb : bo.constant <;> [rfl; exact absurd hboM.2.symm ((hv.buffers_disjoint_args_lets bo hboM.1).2.2 (by simp [hcb]) f hf o ho)], by simp [hboM.2, hProdO]⟩
      obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (hLCPar bo hIntO (hboM.2.symm ▸ hStPar)); have hLP := hInvLoop.hLiveProps bo info (hboM.2 ▸ hfbo) hLv
      obtain ⟨pB, ePB, hPB, hEvPB, _⟩ := hLP.hCurDom ⟨f, hboM.2.symm ▸ hProdO, hAncParF⟩ (by rw [hLP.hRootSym, hboM.2]; exact hMutO.1) (by rw [hLP.hRootSym, hboM.2]; exact hMutO.2)
      exact ⟨pB, ePB, hboM.2 ▸ hPB, hEvPB⟩
  obtain ⟨_, parBox', _, hParB', _, hParLen, _, hParSafe, _⟩ := ctx.hf.bounds_complete (ctx.spec.loops.parentOf r) hParLt bo hboM.1; rw [hboM.2, hParB, Option.some.injEq] at hParB'; subst parBox'
  refine ⟨parBox, eParBox, hParB, (evalPureBox_agreeOn_foldScope hParSafe hAgLoop).symm.trans hEvParBLoop, fun c hcPar => ?_⟩
  obtain ⟨_, b2, _, hfb2, hDimLt2, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 o.buffer d hdCrop
  have hdLtP : d < parBox.length := by rw [hParLen, Option.some.inj (hfbo.symm.trans hfb2)]; exact hDimLt2
  have hpiv : parBox[d]? = some parBox[d] := List.getElem?_eq_getElem hdLtP
  obtain ⟨pLo, pHi, hEvPiv, hSubLB⟩ := hSFV.covers_crops o.buffer d hdCrop parBox parBox[d] hParB hpiv ctx.opEnv.exprFns loopEnv iv.min iv.max hEvLBLoop
  obtain ⟨oiP, hGetE, hEvPiv2⟩ := (evalPureBox_getElem?_ok hEvParBLoop).2 d parBox[d] hpiv; rw [hEvPiv, Except.ok.injEq] at hEvPiv2; subst oiP
  have hInLB := optIntervalSubset_contains hSubLB (hcPar d (some pLo) (some pHi) hGetE)
  obtain ⟨iters', hIters', i, hiMem, hLoI, hHiI⟩ := loopIters_covers_interval hStepPos (iv := iv) ⟨hInLB.1 iv.min rfl, hInLB.2 iv.max rfl⟩
  rw [hIters, Option.some.injEq] at hIters'; subst iters'
  exact hAll i hiMem f hf hAf o ho hMutO hEsc d hdCrop parBox eParBox hParB hEvParBLoop c hcPar hLoI hHiI

private theorem makeLoop_forLoop_spec (fuel : Nat) (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hInvIn : SimInv ctx (ctx.spec.loops.parentOf r) env live done st) (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live)
    (hPreIn : ScopePreDone ctx r env done []) (hChild : ChildLoopHyp ctx fuel r)
    (hStepPosFn : ∀ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → 0 < step)
    (hStepMwC : CompleteCtx ctx → ∃ step mw, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step ∧ 0 < step ∧ evalPureInt ctx.opEnv.exprFns env sa.maxWorkers = .ok mw)
    (hAgLoop : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → loopEnv w = env w)
    (hInvDropOMV : ∀ iv : Interval, evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some iv.min, some iv.max) →
      SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done st ∧
      (∀ done' st', SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done' st' → SimInv ctx (ctx.spec.loops.parentOf r) env live done' st') ∧
      (∀ mv, sfi.origMinVar? = some mv → loopEnv mv = some (.int iv.min))) :
    StmtSpec ctx loopEnv st (.loop sa.loopVar sa.maxWorkers sfi.loopBounds (some sa.step)
      ((ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al r (scopeBody1 ctx.al fuel r))))
      (fun st' => ∃ done' : DonePred, SimInv ctx (ctx.spec.loops.parentOf r) env live done' st' ∧
        ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r live env done done' ∧ st.heap.allocs.length ≤ st'.heap.allocs.length) := by
  have hv := ctx.ha.resolved_valid; obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind; have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hAg0Loop : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → loopEnv w = env w := fun w hw0 =>
    hAgLoop w (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff ctx.hf).mpr hw0))
  refine StmtSpec.forLoop hScV.maxWorkers_safe.1 (fun e he => he.elim (fun h => (hSFV.loopBounds_safe.1 e h).1) (fun h => (hSFV.loopBounds_safe.2 e h).1))
    (fun e he => Option.some.inj he ▸ hScV.step_safe.1) (fun _ step iv iters _ hEvLB hEvStp hIters => ?_) fun cctx => ?_
  · obtain ⟨hInvLoop, hDropInv, hBindOMV⟩ := hInvDropOMV iv hEvLB
    have hStepPos : 0 < step := hStepPosFn step ((evalPureInt_agreeOn_scope hScV.step_safe hAg0Loop).symm.trans hEvStp)
    have hLBParLoop : ∀ sfi', ctx.fp.findScopeFold? r = some sfi' →
        ∃ lbLo lbHi, evalPureInterval ctx.opEnv.exprFns loopEnv sfi'.loopBounds = .ok (some lbLo, some lbHi) ∧ ∀ mv, sfi'.origMinVar? = some mv → loopEnv mv = some (.int lbLo) :=
      fun sfi' hF' => by rw [hSfi, Option.some.injEq] at hF'; subst sfi'; exact ⟨iv.min, iv.max, hEvLB, hBindOMV⟩
    obtain ⟨_, hLCNDisj, hCovOut, hCovInt⟩ := loopCropNodes_cover_props hr1 hrLt hInvLoop
    let LoopInv : List Int → RuntimeState → Prop := fun suff curSt =>
      ∃ pref curDone, iters = pref ++ suff ∧ SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live curDone curSt ∧
        DonePreserved ctx r live done curDone ∧ IterTiledDone ctx r loopEnv step pref curDone ∧
        IterSlidePrev ctx r sa loopEnv pref curDone ∧ st.heap.allocs.length ≤ curSt.heap.allocs.length
    refine ⟨LoopInv, ⟨[], done, rfl, hInvLoop, DonePreserved.refl .., fun _ h => by simp at h, fun p _ h => by cases p <;> simp at h, Nat.le_refl _⟩,
      fun st' ⟨pref, done', hSp, hInvL', hPres', hAll', _, hLen'⟩ => by
        rw [List.append_nil] at hSp; subst pref
        exact ⟨done', hDropInv done' st' hInvL', ⟨hPres', iterTiledDone_to_childPost hr1 hrLt hSfi hInvLoop hLCPar hAgLoop hEvLB hStepPos hIters hAll'⟩, hLen'⟩,
      fun i rest curSt ⟨pref, curDone, hSplit, hInvC, hPres, hPrefDone, hPrevRaw, hLen⟩ => ?_⟩
    obtain ⟨hIEq, hLbLeI, hPrefLtI, hPrevEq⟩ := loopIters_split_props hStepPos hIters hSplit
    refine loopCrops_enter_spec hFind (ctx.ap.resolved.loopCrops r) (fun _ h => h) (hv.loopCrops_valid r hr1 hrLt).2.1 (fun _ _ => by simp)
      (EnterLoopInv.init hr1 hrLt hFind hInvC hLCPar i hEvStp hStepPos hLBParLoop) fun _ _ hEntC =>
      emitLoopCrops_spec hFind (fun n hn => by simp only [List.append_nil]; exact hLCNDisj n hn) hEntC fun envR liveR hEntR => ?_
    obtain ⟨hInvR, hLBSR⟩ := hEntR.to_simInv (by simp only [List.append_nil]; exact ⟨hCovOut, hCovInt⟩)
    refine (makeLoop_body1_spec_of_child fuel hrLt hInvR hLBSR (enterLoop_scopePreDone hrLt hInvIn hPreIn hPres hAgLoop hEntR)
      (enterLoop_slideCarryInv hr1 hrLt hFind hSfi hEvLB hEntR hIEq hLbLeI hPrevEq hPrevRaw) hChild).conseq fun st1 ⟨done1, hInvR1, hPostR1, hLen1⟩ => ?_
    have hPresStep := DonePreserved.lift_parent (LoopNest.Ancestor.refl r) hEntR.hLiveDom
      (fun v iA iR hA hR => let ⟨hRS, _, hD, _, _, _, _, _, _, _, hSub, _⟩ := hEntR.hLiveSameBase v iA iR hA hR; ⟨hRS, hD, hSub⟩) hPostR1.1
    exact ⟨pref ++ [i], done1, by rw [hSplit]; simp, hInvR1.backToParent hEntR, hPres.trans hPresStep,
      iterTiledDone_step hr1 hrLt hFind hSfi hInvC hInvR hEntR hPostR1 hPresStep hPrefLtI hPrefDone,
      iterSlidePrev_step hr1 hrLt hFind hEntR hPostR1, Nat.le_trans hLen hLen1⟩
  · obtain ⟨step, mw, hEvStp, hStepPos, hEvMw⟩ := hStepMwC cctx; obtain ⟨lbLo, lbHi, hEvLB⟩ := cctx.evalLoopBounds_ok hr1 hrLt hSfi hInvIn
    obtain ⟨iters, hIters, _⟩ := mem_loopIters_pos (iv := ⟨lbLo, lbHi⟩) hStepPos 0
    exact ⟨mw, step, ⟨lbLo, lbHi⟩, iters, (evalPureInt_agreeOn_scope hScV.maxWorkers_safe hAg0Loop).trans hEvMw,
      (evalPureInterval_agreeOn_foldScope hSFV.loopBounds_safe hAgLoop).trans hEvLB, (evalPureInt_agreeOn_scope hScV.step_safe hAg0Loop).trans hEvStp, hIters⟩

end MakeLoopHelpers

/-! ### Main Scope Recursion Unified Specification & Projections -/

/-- **Main Scope Recursion Unified Specification (`makeLoop_spec`)**:
    handles both root (`r = 0`, where `parentOf 0 = 0`) and loop scopes (`r ≥ 1`, executed at `parentOf r`),
    unifying soundness and (under `CompleteCtx`) completeness behind `StmtSpec`. -/
theorem makeLoop_spec {ctx : SimCtx} :
    ∀ (fuel : Nat) (r : LoopRef) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState},
      r < ctx.spec.loops.size → ctx.spec.loops.size - r < fuel →
      SimInv ctx (ctx.spec.loops.parentOf r) env live done st →
      (r = 0 → LiveBeforeScope ctx 0 live) → (1 ≤ r → LiveComplete ctx (ctx.spec.loops.parentOf r) live) →
      ScopePreDone ctx r env done [] →
      StmtSpec ctx env st (makeLoop ctx.al fuel r) (fun st' => ∃ done' : DonePred,
        SimInv ctx (ctx.spec.loops.parentOf r) env live done' st' ∧
        ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r live env done done' ∧ st.heap.allocs.length ≤ st'.heap.allocs.length)
  | 0, _, _, _, _, _, _, hFuel, _, _, _, _ => by omega
  | fuel + 1, r, env, live, done, st, hrLt, hFuel, hInvIn, hLBS0, hLCPar, hPreIn => by
    have hv := ctx.ha.resolved_valid
    have hChild : ChildLoopHyp ctx fuel r := fun c hc1 hcLt hParC _ _ _ _ hInvC hLCF hPreC' => by
      have hParLtC : r < c := hParC ▸ LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
      have hFuelC : ctx.spec.loops.size - c < fuel := Nat.lt_of_lt_of_le (Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC) (Nat.lt_succ_iff.mp hFuel)
      exact hParC ▸ makeLoop_spec fuel c hcLt hFuelC (hParC.symm ▸ hInvC) (fun h => absurd h (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCF) hPreC'
    by_cases hr0 : r = 0
    · subst hr0; simp only [makeLoop, beq_self_eq_true, ↓reduceIte]
      exact (makeLoop_body1_spec_of_child fuel hrLt hInvIn (hLBS0 rfl) hPreIn (fun h => absurd h (by decide)) hChild).conseq
        fun _ ⟨done', hInv', hPost', hLen'⟩ => ⟨done', hInv', ⟨hPost'.1, hPost'.2.1⟩, hLen'⟩
    · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      obtain ⟨sa, node, hFind, hGetNode, hScV⟩ := ctx.ha.scopes_complete r hr1 hrLt
      obtain ⟨sfi, sa', hSfi, hSa', hSFV⟩ := ctx.hf.scopeFolds_complete r hr1 hrLt; rw [hFind, Option.some.injEq] at hSa'; subst sa'
      simp only [makeLoop, beq_false_of_ne hr0, Bool.false_eq_true, ↓reduceIte, hFind, hSfi]
      have hParLtR := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt; have hParLt := Nat.lt_trans hParLtR hrLt
      have hStepMwC : CompleteCtx ctx → ∃ step mw, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step ∧ 0 < step ∧ evalPureInt ctx.opEnv.exprFns env sa.maxWorkers = .ok mw := fun cctx => by
        rw [loopNest_get?_eq hr1] at hGetNode; obtain ⟨⟨step, hS, hPos⟩, ⟨mw, hM⟩⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hGetNode)
        exact ⟨step, mw, (evalPureInt_agreeOn_scope hScV.step_safe hInvIn.hAg0).trans ((hScV.eval_step ctx.hSan).trans hS), hPos,
          (evalPureInt_agreeOn_scope hScV.maxWorkers_safe hInvIn.hAg0).trans ((hScV.eval_maxWorkers ctx.hSan).trans hM)⟩
      refine stmtSpec_stepCheck hr1 hrLt hFind (fun cctx => let ⟨step, _, hS, hPos, _⟩ := hStepMwC cctx; ⟨step, hS, hPos⟩) fun hStepPosFn => ?_
      cases hOmv : sfi.origMinVar? with
      | none =>
        exact makeLoop_forLoop_spec fuel hr1 hrLt hFind hSfi hInvIn (hLCPar hr1) hPreIn hChild hStepPosFn hStepMwC (fun _ _ => rfl)
          fun _ _ => ⟨hInvIn, fun _ _ h => h, fun _ hm => by rw [hOmv] at hm; cases hm⟩
      | some mv =>
        obtain ⟨eMin, hEMin⟩ : ∃ eMin, sfi.loopBounds.min = some eMin := by have := hSFV.loopBounds_bounded; simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at this; exact this.1
        have hEMinSafe := hSFV.loopBounds_safe.1 eMin hEMin
        have hAgPar : ∀ val w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → (env.set mv val) w = env w := fun val w hw =>
          Env.set_ne env _ (origMinVar_ne_of_okVarAtFoldScope_not_anc ctx.hf hr1 hrLt hParLt (fun hA => Nat.not_le.mpr hParLtR (LoopNest.Ancestor_le hv.tree_wf hParLt hA)) hSfi hOmv hw)
        simp only [hEMin, Option.getD_some]
        refine StmtSpec.letBind hEMinSafe.1 (fun val hEvVal => makeLoop_forLoop_spec fuel hr1 hrLt hFind hSfi hInvIn (hLCPar hr1) hPreIn hChild hStepPosFn hStepMwC (hAgPar val) fun iv hEvLB => ?_) fun cctx => ?_
        · have hValEq : val = .int iv.min := Except.ok.inj (hEvVal.symm.trans ((evalPureExpr_agreeOn ctx.opEnv.exprFns eMin fun w hw => hAgPar val w (hEMinSafe.2.2 w hw)).symm.trans
            (evalPureInt_eq_ok_iff.mp (by have h := ((evalPureInterval_iff ..).mp hEvLB).1; rwa [hEMin] at h))))
          subst val
          exact ⟨hInvIn.set_origMinVar hr1 hrLt hSfi hOmv iv.min, fun _ _ h => h.drop_origMinVar hr1 hrLt hSfi hOmv, fun mv' hm' => by rw [hOmv, Option.some.injEq] at hm'; subst mv'; simp [Env.set]⟩
        · obtain ⟨lbLo, _, hEvLB⟩ := cctx.evalLoopBounds_ok hr1 hrLt hSfi hInvIn
          exact ⟨.int lbLo, evalPureInt_eq_ok_iff.mp (by have h := ((evalPureInterval_iff ..).mp hEvLB).1; rwa [hEMin] at h)⟩

/-- **Main Scope Recursion Soundness (`makeLoop_sound`)**:
    handles both root (`r = 0`, where `parentOf 0 = 0`) and loop scopes (`r ≥ 1`, executed at `parentOf r`). -/
theorem makeLoop_sound {ctx : SimCtx} :
    ∀ (fuel : Nat) (r : LoopRef) {env : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState},
      r < ctx.spec.loops.size → ctx.spec.loops.size - r < fuel →
      SimInv ctx (ctx.spec.loops.parentOf r) env live done st →
      (r = 0 → LiveBeforeScope ctx 0 live) → (1 ≤ r → LiveComplete ctx (ctx.spec.loops.parentOf r) live) →
      ScopePreDone ctx r env done [] → EvalStmt ctx.rtEnv env st (makeLoop ctx.al fuel r) (.ok st') →
      ∃ done' : DonePred, SimInv ctx (ctx.spec.loops.parentOf r) env live done' st' ∧
        ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r live env done done' ∧ st.heap.allocs.length ≤ st'.heap.allocs.length :=
  fun fuel r _ _ _ _ st' hrLt hFuel hInvIn hLBS0 hLCPar hPreIn hEv =>
    (makeLoop_spec fuel r hrLt hFuel hInvIn hLBS0 hLCPar hPreIn).sound st' hEv

/-- Corollary of `makeLoop_sound`: soundness of the inner `body1` (alias-depth-sorted scope-owned
    decls + items) at scope `r`, used by `makeLoop_complete` to advance `SimInv` across loop iterations. -/
theorem makeLoop_body1_sound {ctx : SimCtx} (fuel : Nat) (r : LoopRef)
    {env : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState}
    (hrLt : r < ctx.spec.loops.size) (hFuel : ctx.spec.loops.size - r < fuel + 1)
    (hInv : SimInv ctx r env live done st) (hLBS : LiveBeforeScope ctx r live)
    (hPre : ScopePreDone ctx r env done []) (hSlide : SlideCarryInv ctx r env done [])
    (hEv : EvalStmt ctx.rtEnv env st ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)).foldr (emitBufferDecl ctx.al)
      (Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map fun item => match item with
        | .directFunc fid => match ctx.ap.findSanFunc? fid with | some sf => emitFunc ctx.al sf | none => .nop
        | .childLoop childRef => makeLoop ctx.al fuel childRef))) (.ok st')) :
    ∃ done' : DonePred, SimInv ctx r env live done' st' ∧ ScopePostDone ctx r live env done done' ∧ st.heap.allocs.length ≤ st'.heap.allocs.length :=
  (makeLoop_body1_spec_of_child fuel hrLt hInv hLBS hPre hSlide fun c hc1 hcLt hParC _ _ _ _ hInvC hLCF hPreC' => by
    have hParLtC : r < c := hParC ▸ LoopNest.parentOf_lt ctx.ha.resolved_valid.tree_wf (Nat.ne_of_gt hc1) hcLt
    have hFuelC : ctx.spec.loops.size - c < fuel := Nat.lt_of_lt_of_le (Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC) (Nat.lt_succ_iff.mp hFuel)
    exact hParC ▸ makeLoop_spec fuel c hcLt hFuelC (hParC.symm ▸ hInvC) (fun h => absurd h (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCF) hPreC').sound st' hEv

/-- **Main Scope Recursion Completeness (`makeLoop_complete`)**:
    under `CompleteCtx`, `makeLoop al fuel r` always evaluates cleanly with `EvalStmtValid` to `.ok st'`. -/
theorem makeLoop_complete {ctx : SimCtx} (cctx : CompleteCtx ctx) :
    ∀ (fuel : Nat) (r : LoopRef) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState},
      r < ctx.spec.loops.size → ctx.spec.loops.size - r < fuel →
      SimInv ctx (ctx.spec.loops.parentOf r) env live done st →
      (r = 0 → LiveBeforeScope ctx 0 live) → (1 ≤ r → LiveComplete ctx (ctx.spec.loops.parentOf r) live) →
      ScopePreDone ctx r env done [] →
      ∃ st' : RuntimeState, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (makeLoop ctx.al fuel r) (.ok st') :=
  fun fuel r _ _ _ _ hrLt hFuel hInvIn hLBS0 hLCPar hPreIn =>
    (makeLoop_spec fuel r hrLt hFuel hInvIn hLBS0 hLCPar hPreIn).complete cctx

end Slinky.Builder
