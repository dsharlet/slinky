/-
Syntactic properties of `preWrapPipe` (`PreWrapProps`, `preWrapPipe_props`,
`emitBufferDecl_pureExprs`, `emitFunc_isPureSeq`, `implementCopies_isPureSeq`) and
splitting a `NoFailTrace` at its first parallel loop spawn and matching `ret_joinLoop`
(`FirstParSplit`, `split_first_parallel_loop`).
-/

module

public import Slinky.Builder.Concurrency.NoFail
public import Slinky.Builder.Soundness.TopLevel

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Syntactic Properties of `preWrapPipe` -/

section SyntacticProps

theorem mem_of_mem_zipIdx {α : Type _} {xs : List α} {x : α} {i : Nat}
    (h : (x, i) ∈ xs.zipIdx) : x ∈ xs := by
  obtain ⟨k, hk, hEq⟩ := List.getElem_of_mem h
  simp only [List.length_zipIdx] at hk
  rw [List.getElem_zipIdx] at hEq
  exact (Prod.mk.inj hEq).1 ▸ List.getElem_mem hk

theorem stmtListSyncWellFormed_iff :
    ∀ {xs : List Stmt}, stmtListSyncWellFormed xs = true ↔ ∀ s ∈ xs, stmtSyncWellFormed s = true
  | [] => by simp [stmtListSyncWellFormed]
  | _ :: rest => by
    simp only [stmtListSyncWellFormed, Bool.and_eq_true, List.mem_cons, forall_eq_or_imp,
      stmtListSyncWellFormed_iff]

theorem stmtListIsPureSeq_iff :
    ∀ {xs : List Stmt}, stmtListIsPureSeq xs = true ↔ ∀ s ∈ xs, stmtIsPureSeq s = true
  | [] => by simp [stmtListIsPureSeq]
  | _ :: rest => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true, List.mem_cons, forall_eq_or_imp,
      stmtListIsPureSeq_iff]

theorem stmtSyncWellFormed_mkBlock {xs : List Stmt}
    (h : ∀ s ∈ xs, stmtSyncWellFormed s = true) :
    stmtSyncWellFormed (Stmt.mkBlock xs) = true := by
  unfold Stmt.mkBlock; dsimp only
  suffices ∀ flat : List Stmt, (∀ s ∈ flat, stmtSyncWellFormed s = true) →
      stmtSyncWellFormed (match flat with | [] => .nop | [s] => s | xs => .block xs) = true by
    refine this _ fun s hs => ?_
    rw [List.mem_flatMap] at hs; rcases hs with ⟨x, hx, hmem⟩; have hxW := h x hx
    cases x with
    | nop => simp at hmem
    | block _ => exact stmtListSyncWellFormed_iff.mp hxW s hmem
    | _ => simp only [List.mem_singleton] at hmem; subst hmem; exact hxW
  rintro (_ | ⟨a, _ | ⟨b, bs⟩⟩) hFlat
  · rfl
  · exact hFlat a List.mem_cons_self
  · exact stmtListSyncWellFormed_iff.mpr hFlat

theorem stmtIsPureSeq_mkBlock {xs : List Stmt}
    (h : ∀ s ∈ xs, stmtIsPureSeq s = true) :
    stmtIsPureSeq (Stmt.mkBlock xs) = true := by
  unfold Stmt.mkBlock; dsimp only
  suffices ∀ flat : List Stmt, (∀ s ∈ flat, stmtIsPureSeq s = true) →
      stmtIsPureSeq (match flat with | [] => .nop | [s] => s | xs => .block xs) = true by
    refine this _ fun s hs => ?_
    rw [List.mem_flatMap] at hs; rcases hs with ⟨x, hx, hmem⟩; have hxP := h x hx
    cases x with
    | nop => simp at hmem
    | block _ => exact stmtListIsPureSeq_iff.mp hxP s hmem
    | _ => simp only [List.mem_singleton] at hmem; subst hmem; exact hxP
  rintro (_ | ⟨a, _ | ⟨b, bs⟩⟩) hFlat
  · rfl
  · exact hFlat a List.mem_cons_self
  · exact stmtListIsPureSeq_iff.mpr hFlat

theorem isPureIntervalExpr_of_safe {P : Var → Prop} {iv : IntervalExpr}
    (h : IntervalSafe P iv) : isPureIntervalExpr iv = true := by
  simp only [isPureIntervalExpr, Bool.and_eq_true]
  exact ⟨by cases hm : iv.min with | none => rfl | some e => exact (h.1 e hm).1,
         by cases hM : iv.max with | none => rfl | some e => exact (h.2 e hM).1⟩

theorem box_all_pureInterval_of_safe {P : Var → Prop} {box : BoxExpr}
    (h : BoxSafe P box) : box.all isPureIntervalExpr = true :=
  List.all_eq_true.mpr fun iv hiv => isPureIntervalExpr_of_safe (h iv hiv)

theorem isPureExprList_of_forall {es : List Expr}
    (h : ∀ e ∈ es, isPureExpr e = true) : isPureExprList es = true := by
  induction es with
  | nil => rfl
  | cons e r ih =>
    simp only [isPureExprList, Bool.and_eq_true]
    exact ⟨h e List.mem_cons_self, ih fun x hx => h x (List.mem_cons_of_mem _ hx)⟩

theorem isPureExprLets_of_forall' {ls : List (Var × Expr)}
    (h : ∀ p ∈ ls, isPureExpr p.2 = true) : isPureExprLets ls = true := by
  induction ls with
  | nil => rfl
  | cons p r ih =>
    simp only [isPureExprLets, Bool.and_eq_true]
    exact ⟨h p List.mem_cons_self, ih fun q hq => h q (List.mem_cons_of_mem _ hq)⟩

theorem isPureExpr_simpAddOff {a b : Expr} (ha : isPureExpr a = true)
    (hb : isPureExpr b = true) : isPureExpr (simpAddOff a b) = true := by
  unfold simpAddOff
  split
  · exact hb
  · split
    · exact ha
    · simp [Expr.add, isPureExpr, ha, hb]

theorem isPureExpr_semPtrExpr {semSym : Var} {r c : Expr}
    (hr : isPureExpr r = true) (hc : isPureExpr c = true) :
    isPureExpr (semPtrExpr semSym r c) = true := by
  simp [semPtrExpr, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList, hr, hc]

theorem isPureExpr_boxEndpointsEvalCheck {box : BoxExpr} (h : BoxSafe (fun _ => True) box) :
    isPureExpr (boxEndpointsEvalCheckExpr box) = true := by
  refine isPureExpr_exprAll fun e he => ?_
  obtain ⟨iv, hiv, hmem⟩ := List.mem_flatMap.mp he
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hmem
  simp only [Expr.eq, isPureExpr, Bool.and_self]
  rcases List.mem_append.mp hx with h1 | h2
  · cases hm : iv.min <;> simp [hm] at h1; subst x; exact ((h iv hiv).1 _ hm).1
  · cases hM : iv.max <;> simp [hM] at h2; subst x; exact ((h iv hiv).2 _ hM).1

theorem emitCopyEdge_isPureSeq {al : AliasedPipeline} {copyOp : Option CopyOpId}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {padSym? : Option Var}
    (hIn : sinp.inputCrop.all isPureIntervalExpr = true)
    (hOut : sinp.outputCrop.all isPureIntervalExpr = true)
    (hSl : isPureExprOptList sinp.outputSlice = true)
    (hSrcX : isPureExprList (sinp.bounds.map fun iv => iv.min.getD (.const 0)) = true) :
    stmtIsPureSeq (emitCopyEdge al copyOp o sinp padSym?) = true := by
  unfold emitCopyEdge; dsimp only
  split <;> split <;> split <;> simp [stmtIsPureSeq, hIn, hOut, hSl, hSrcX]

theorem emitFunc_isPureSeq {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {sf : SanitizedFunc} (hsf : sf ∈ al.ap.sanFuncs) :
    stmtIsPureSeq (emitFunc al sf) = true := by
  have hSfP := hal.folded_valid.base_valid.sanFuncs_props sf hsf
  have hSinp : ∀ sinp ∈ sf.inputs,
      sinp.inputCrop.all isPureIntervalExpr = true ∧
      sinp.outputCrop.all isPureIntervalExpr = true ∧
      isPureExprOptList sinp.outputSlice = true ∧
      isPureExprList (sinp.bounds.map fun iv => iv.min.getD (.const 0)) = true := by
    intro sinp hm
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hm
    have hkO : k < sf.orig.inputs.length := by have := hSfP.inputs_len; omega
    have hIP := hSfP.inputProps k sinp sf.orig.inputs[k] (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
    refine ⟨box_all_pureInterval_of_safe hIP.inputCrop_safe,
      box_all_pureInterval_of_safe hIP.outputCrop_safe, hIP.outputSlice_safe.1,
      isPureExprList_of_forall fun e he => ?_⟩
    obtain ⟨iv, hiv, rfl⟩ := List.mem_map.mp he
    cases hmin : iv.min with | none => rfl | some e0 => exact ((hIP.bounds_safe iv hiv).1 e0 hmin).1
  unfold emitFunc
  cases hk : sf.orig.kind with
  | call _ _ _ =>
    exact isPureExprList_of_forall fun e he => by
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp he; rfl
  | copy copyOp isPadded =>
    dsimp only
    cases hOuts : sf.orig.outputs with
    | nil => rfl
    | cons o rest =>
      cases rest with
      | cons _ _ => rfl
      | nil =>
        cases isPadded with
        | true =>
          dsimp only
          cases hIns : sf.inputs with
          | nil => rfl
          | cons a r1 => cases r1 with
            | nil => rfl
            | cons b r2 => cases r2 with
              | cons _ _ => rfl
              | nil =>
                obtain ⟨h1, h2, h3, h4⟩ := hSinp a (by simp [hIns])
                exact emitCopyEdge_isPureSeq h1 h2 h3 h4
        | false =>
          dsimp only
          refine stmtIsPureSeq_mkBlock fun st hst => ?_
          obtain ⟨⟨sinp, idx⟩, hMem, hF⟩ := List.mem_filterMap.mp hst
          split at hF; · cases hF
          simp only [Option.some.injEq] at hF; subst st
          obtain ⟨h1, h2, h3, h4⟩ := hSinp sinp (mem_of_mem_zipIdx hMem)
          exact emitCopyEdge_isPureSeq h1 h2 h3 h4

theorem rawBoundsAt_pure {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {r : LoopRef} {b : BufferExpr} (hr : r < spec.loops.size)
    (hb : b ∈ spec.buffers) {box : BoxExpr} (hBox : al.folded.rawBoundsAt r b.sym = some box) :
    box.all isPureIntervalExpr = true := by
  obtain ⟨rawB, _, hR, _, _, _, hSafe, _, _⟩ := hal.folded_valid.bounds_complete r hr b hb
  rw [hR, Option.some.injEq] at hBox; subst box; exact box_all_pureInterval_of_safe hSafe

theorem curBoundsAt_pure {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {r : LoopRef} {b : BufferExpr} (hr : r < spec.loops.size)
    (hb : b ∈ spec.buffers) {box : BoxExpr} (hBox : al.folded.curBoundsAt r b.sym = some box) :
    box.all isPureIntervalExpr = true := by
  obtain ⟨_, curB, _, hC, _, _, _, hSafe, _⟩ := hal.folded_valid.bounds_complete r hr b hb
  rw [hC, Option.some.injEq] at hBox; subst box; exact box_all_pureInterval_of_safe hSafe

theorem mem_sortOwnedNodes_props {al : AliasedPipeline} {r : LoopRef} {n : BufferNode}
    (hn : n ∈ sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)) :
    n ∈ al.ap.nodes ∧ n.isInput = false ∧ n.isOutput = false ∧ n.isConstant = false ∧ n.storeAt = r := by
  have hm := (sortNodesByAliasDepth_perm al.forest (scopeOwnedNodes al.ap r)).mem_iff.mp hn
  obtain ⟨hMem, hCond⟩ := List.mem_filter.mp hm
  simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hCond
  exact ⟨hMem, hCond.1.1.1.1, hCond.1.1.1.2, hCond.1.1.2, hCond.2⟩

theorem emitBufferDecl_pureExprs {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {n : BufferNode} (hn : n ∈ al.ap.nodes)
    (hStLt : n.storeAt < spec.loops.size) (hNotIn : n.isInput = false) (hNotOut : n.isOutput = false) :
    let rawAt := (al.folded.rawBoundsAt n.storeAt n.sym).getD n.allocBounds
    isPureExpr n.elemSize = true ∧ rawAt.all isPureIntervalExpr = true ∧
    (al.forest.parentOf? n.sym = none →
      ((al.physBoundsAtStore n.sym).zipIdx.map fun (iv, d) =>
        ({ bounds := iv, stride := none,
           foldFactor := (al.folded.dimFoldAt n.sym d).map fun fi => Expr.const fi.factor } : DimExpr)).all isPureDimExpr = true) ∧
    (∀ parentSym tr, al.forest.parentOf? n.sym = some (parentSym, tr) →
      (∀ slices, tr.emitKind = .sliceView slices → isPureExprOptList slices = true) ∧
      (∀ offs inh, tr.emitKind = .shiftedMakeBuffer offs inh →
        isPureExprOptList (rawAt.zipIdx.map fun (iv, d) =>
          if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))) = true ∧
        (rawAt.zipIdx.map fun (iv, d) =>
          ({ bounds := iv, stride := none,
             foldFactor := if inh.getD d false then (al.effectiveDimFoldAt n.sym d).map fun fi => Expr.const fi.factor else none } : DimExpr)).all isPureDimExpr = true)) := by
  have ha := hal.folded_valid.base_valid
  obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ha hn
  have hNV := ha.nodeValid hbMem (hbSym ▸ hfn)
  have hbNotIn : n.expr.sym ∉ spec.inputs := by
    have := hNV.isInput_eq; rw [hNotIn] at this; exact of_decide_eq_false this.symm
  have hbNotOut : n.expr.sym ∉ spec.outputs := by
    have := hNV.isOutput_eq; rw [hNotOut] at this; exact of_decide_eq_false this.symm
  have hRawPure : ((al.folded.rawBoundsAt n.storeAt n.sym).getD n.allocBounds).all isPureIntervalExpr = true := by
    obtain ⟨rawB, _, hR, _, _, _, hSafe, _, _⟩ := hal.folded_valid.bounds_complete n.storeAt hStLt n.expr hbMem
    rw [← hbSym, hR]; exact box_all_pureInterval_of_safe hSafe
  refine ⟨(hNV.elemSize_safe hbNotIn hbNotOut).1, hRawPure, fun _ => ?_, fun parentSym tr hPar => ?_⟩
  · have hPhysPure : (al.physBoundsAtStore n.sym).all isPureIntervalExpr = true := by
      unfold AliasedPipeline.physBoundsAtStore
      cases hPh : al.forest.physBoundsOf? n.sym with
      | none => rw [hfn]; exact hRawPure
      | some pb =>
        have hGr := hal.physBounds_only_grown n.sym (by simp [hPh])
        obtain ⟨n', pBox', origBox', gv⟩ := hal.grown_valid n.sym hGr
        have hEq := gv.physBounds; rw [hPh, Option.some.injEq] at hEq; subst pBox'
        exact box_all_pureInterval_of_safe gv.boxSafe
    rw [List.all_eq_true]; intro de hde
    obtain ⟨⟨iv, d⟩, hMem, rfl⟩ := List.mem_map.mp hde
    simp only [isPureDimExpr, isPureOptExpr, Bool.and_true, Bool.and_eq_true]
    exact ⟨List.all_eq_true.mp hPhysPure iv (mem_of_mem_zipIdx hMem), by cases al.folded.dimFoldAt n.sym d <;> rfl⟩
  · have hEV := hal.edges_valid n.sym parentSym tr (by
      unfold AliasForest.parentOf? at hPar
      obtain ⟨⟨c, p', t'⟩, hF, hEq⟩ := Option.map_eq_some_iff.mp hPar
      have hMem := List.mem_of_find?_eq_some hF
      have hBeq := List.find?_some hF; simp only [beq_iff_eq] at hBeq
      dsimp only at hEq; rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩; exact hBeq ▸ hMem)
    obtain ⟨_, _, _, _, _, _, _, _, _, _, hEP⟩ := hEV.unpack
    refine ⟨fun slices hKind => ?_, fun offs inh hKind => ?_⟩
    · have hEK := hEP.emitKind_valid; unfold AliasEdgeEmitKindValid at hEK; rw [hKind] at hEK; dsimp only at hEK
      have hSlEq : slices = tr.outputSlice := hEK.slices_eq.trans (hEP.bwd_outputSlice_eq hEK.isBackward).symm
      have hAll : ∀ s? ∈ slices, isPureOptExpr s? = true := fun s? hs => by
        cases s? with | none => rfl | some e => exact (hEP.outputSlice_safe (some e) (hSlEq ▸ hs) e rfl).1
      suffices ∀ xs : List (Option Expr), (∀ s? ∈ xs, isPureOptExpr s? = true) → isPureExprOptList xs = true from
        this slices hAll
      intro xs; induction xs with
      | nil => intro _; rfl
      | cons x r ih =>
        intro hX; cases x with
        | none => exact ih fun y hy => hX y (List.mem_cons_of_mem _ hy)
        | some e =>
          simp only [isPureExprOptList, Bool.and_eq_true]
          exact ⟨hX (some e) List.mem_cons_self, ih fun y hy => hX y (List.mem_cons_of_mem _ hy)⟩
    · have hEK := hEP.emitKind_valid; unfold AliasEdgeEmitKindValid at hEK; rw [hKind] at hEK; dsimp only at hEK
      have hOffsPure : ∀ off ∈ offs, isPureExpr off = true := fun off hoff => (hEP.offsets_safe off (hEK.offs_eq ▸ hoff)).1
      constructor
      · suffices ∀ ps : List (IntervalExpr × Nat), (∀ p ∈ ps, isPureIntervalExpr p.1 = true) →
            isPureExprOptList (ps.map fun (iv, d) =>
              if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))) = true from
          this _ fun p hp => List.all_eq_true.mp hRawPure p.1 (mem_of_mem_zipIdx hp)
        intro ps; induction ps with
        | nil => intro _; rfl
        | cons p r ih =>
          intro hp; simp only [List.map_cons]
          by_cases hInh : inh.getD p.2 false = true
          · simp only [hInh, ↓reduceIte, isPureExprOptList]
            exact ih fun q hq => hp q (List.mem_cons_of_mem _ hq)
          · simp only [hInh, Bool.false_eq_true, ↓reduceIte, isPureExprOptList, Bool.and_eq_true]
            refine ⟨?_, ih fun q hq => hp q (List.mem_cons_of_mem _ hq)⟩
            have h1 := hp p List.mem_cons_self; simp only [isPureIntervalExpr, Bool.and_eq_true] at h1
            have hLo : isPureExpr (p.1.min.getD (.const 0)) = true := by cases hm : p.1.min with | none => rfl | some e => simpa [hm, isPureOptExpr] using h1.1
            have hOff : isPureExpr (offs.getD p.2 (.const 0)) = true := by
              rw [List.getD_eq_getElem?_getD]
              cases hg : offs[p.2]? with | none => rfl | some e => exact hOffsPure e (List.mem_of_getElem? hg)
            exact isPureExpr_simpAddOff hLo hOff
      · rw [List.all_eq_true]; intro de hde
        obtain ⟨⟨iv, d⟩, hMem, rfl⟩ := List.mem_map.mp hde
        simp only [isPureDimExpr, Bool.and_eq_true]
        refine ⟨⟨List.all_eq_true.mp hRawPure iv (mem_of_mem_zipIdx hMem), rfl⟩, ?_⟩
        by_cases hInh : inh.getD d false = true
        · simp only [hInh, ↓reduceIte]; cases al.effectiveDimFoldAt n.sym d <;> rfl
        · simp only [hInh, Bool.false_eq_true, ↓reduceIte]; rfl

private theorem emitBufferDecl_syncWellFormed {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {n : BufferNode} (hn : n ∈ al.ap.nodes)
    (hStLt : n.storeAt < spec.loops.size) (hNotIn : n.isInput = false) (hNotOut : n.isOutput = false)
    {body : Stmt} (hBody : stmtSyncWellFormed body = true) :
    stmtSyncWellFormed (emitBufferDecl al n body) = true := by
  obtain ⟨hElem, hRaw, hNone, hSome⟩ := emitBufferDecl_pureExprs hal hn hStLt hNotIn hNotOut
  have hCloneW : stmtSyncWellFormed (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) = true := by
    cases n.uncroppedSym <;> exact hBody
  unfold emitBufferDecl; dsimp only
  cases hPar : al.forest.parentOf? n.sym with
  | none =>
    cases al.forest.sharedSym? n.sym with
    | none => simp only [stmtSyncWellFormed, hElem, hNone hPar, Bool.true_and, Bool.and_true]; exact hCloneW
    | some _ => simp only [stmtSyncWellFormed, hElem, hNone hPar, hRaw, Bool.true_and, Bool.and_true]; exact hCloneW
  | some p =>
    rcases p with ⟨parentSym, tr⟩; obtain ⟨hSl, hSh⟩ := hSome parentSym tr hPar
    cases hKind : tr.emitKind with
    | cropOnly noCrop =>
      simp only [hKind]; cases noCrop with
      | true => exact hCloneW
      | false => simp only [Bool.false_eq_true, ↓reduceIte, stmtSyncWellFormed, hRaw, Bool.true_and]; exact hCloneW
    | sliceView slices =>
      simp only [hKind]; cases al.forest.viewTmpSym? n.sym with
      | none => simp only [stmtSyncWellFormed, hSl slices hKind, Bool.true_and]; exact hCloneW
      | some _ => simp only [stmtSyncWellFormed, hSl slices hKind, hRaw, Bool.true_and]; exact hCloneW
    | transposeView _ noCrop =>
      simp only [hKind]; cases noCrop with
      | true => exact hCloneW
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        cases al.forest.viewTmpSym? n.sym with
        | none => exact hCloneW
        | some _ => simp only [stmtSyncWellFormed, hRaw, Bool.true_and]; exact hCloneW
    | shiftedMakeBuffer offs inh =>
      simp only [hKind]; obtain ⟨hAt, hMb⟩ := hSh offs inh hKind
      simp only [stmtSyncWellFormed, isPureOptExpr, Expr.bufferAt, isPureExpr, isPureIntrinsic,
        isPureExprOptList, hAt, hElem, hMb, Bool.true_and]; exact hCloneW

private theorem emitLoopCrops_syncWellFormed {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {r : LoopRef} (hr : r < spec.loops.size) {body : Stmt}
    (hBody : stmtSyncWellFormed body = true) :
    stmtSyncWellFormed (emitLoopCrops al r body) = true := by
  unfold emitLoopCrops
  suffices ∀ ns : List BufferNode, (∀ n ∈ ns, n ∈ al.ap.nodes) →
      stmtSyncWellFormed (ns.foldr (fun n acc =>
        if al.isExtReadOnlyRoot n.sym then acc
        else match al.folded.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body) = true from
    this (loopCropNodes al.ap r) fun n hn => (List.mem_filter.mp hn).1
  intro ns; induction ns with
  | nil => intro _; exact hBody
  | cons n rest ih =>
    intro hSub; dsimp only [List.foldr_cons]
    have hRest := ih fun m hm => hSub m (List.mem_cons_of_mem _ hm)
    split; · exact hRest
    cases hC : al.folded.curBoundsAt r n.sym with
    | none => exact hRest
    | some curBox =>
      obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf hal.folded_valid.base_valid (hSub n List.mem_cons_self)
      simp [stmtSyncWellFormed, curBoundsAt_pure hal hr hbMem (hbSym ▸ hC), hRest]

private theorem emitSyncStage_syncWellFormed {semSym lv : Var} {lbMinE stepE : Expr}
    (hpMin : isPureExpr lbMinE = true) (hpStep : isPureExpr stepE = true)
    (S s : Nat) {stgs : List Stmt} (hStgs : ∀ st ∈ stgs, stmtSyncWellFormed st = true) :
    stmtSyncWellFormed (emitSyncStage semSym lv lbMinE stepE S s stgs) = true := by
  have hpK : isPureExpr (Expr.div (.sub (.var lv) lbMinE) stepE) = true := by
    simp [Expr.div, Expr.sub, isPureExpr, hpMin, hpStep]
  have hpPtr : ∀ r c, isPureExpr r = true → isPureExpr c = true →
      isPureExpr (semPtrExpr semSym r c) = true := fun _ _ hr hc => isPureExpr_semPtrExpr hr hc
  unfold emitSyncStage; refine stmtSyncWellFormed_mkBlock fun st hst => ?_
  simp only [List.mem_append, List.mem_singleton] at hst
  rcases hst with (rfl | hm) | rfl
  · simp only [stmtSyncWellFormed, isSyncCheckExpr, Bool.or_eq_true]
    right; split
    · simp only [isSemIntrinsic, Bool.true_and, isPureExprOptList, isPureExpr, Bool.and_true, Bool.and_eq_true]
      exact ⟨hpPtr _ _ rfl (by simp only [Expr.sub, Expr.div, isPureExpr, hpMin, hpStep, Bool.and_self]),
             hpPtr _ _ rfl (by simp only [Expr.sub, Expr.div, isPureExpr, hpMin, hpStep, Bool.and_self])⟩
    · simp only [isSemIntrinsic, Bool.true_and, isPureExprOptList, isPureExpr, Bool.and_true]
      exact hpPtr _ _ rfl (by simp only [Expr.sub, Expr.div, isPureExpr, hpMin, hpStep, Bool.and_self])
  · exact hStgs st hm
  · simp only [stmtSyncWellFormed, isSyncCheckExpr, Bool.or_eq_true]
    right; split
    · simp only [isSemIntrinsic, Bool.true_and, isPureExprOptList, isPureExpr, Bool.and_true, Bool.and_eq_true]
      exact ⟨hpPtr _ _ rfl hpK, hpPtr _ _ rfl hpK⟩
    · simp only [isSemIntrinsic, Bool.true_and, isPureExprOptList, isPureExpr, Bool.and_true]
      exact hpPtr _ _ rfl hpK

private theorem emitSyncBuffers_syncWellFormed {sci : ScopeConcInfo} {sa : ScopeAnalysis}
    {sfi : ScopeFoldInfo} {loopStmt : Stmt}
    (hpMin : isPureExpr (sfi.loopBounds.min.getD (.const 0)) = true)
    (hpMax : isPureExpr (sfi.loopBounds.max.getD (.const 0)) = true)
    (hpStep : isPureExpr sa.step = true)
    (hLoop : stmtSyncWellFormed loopStmt = true) :
    stmtSyncWellFormed (emitSyncBuffers sci sa sfi loopStmt) = true := by
  unfold emitSyncBuffers; dsimp only
  split; swap; · exact hLoop
  cases sci.semSym? with | none => exact hLoop | some semSym =>
  cases sci.semInitVar? with | none => exact hLoop | some initVar =>
  have hpNum : isPureExpr (Expr.div (.sub (sfi.loopBounds.max.getD (.const 0)) (sfi.loopBounds.min.getD (.const 0))) sa.step) = true := by
    simp [Expr.div, Expr.sub, isPureExpr, hpMax, hpMin, hpStep]
  have hpCol : isPureExpr (Expr.max (Expr.div (.sub (sfi.loopBounds.max.getD (.const 0)) (sfi.loopBounds.min.getD (.const 0))) sa.step) (.const (-1))) = true := by
    simp [Expr.max, isPureExpr, hpNum]
  have hDims : ([{ bounds := ⟨some (.const 0), some (.const (sci.syncStages : Int))⟩, stride := none, foldFactor := none },
      { bounds := ⟨some (.const (-(sci.syncStages : Int))),
        some (Expr.max (Expr.div (.sub (sfi.loopBounds.max.getD (.const 0)) (sfi.loopBounds.min.getD (.const 0))) sa.step) (.const (-1)))⟩,
        stride := none, foldFactor := none }] : List DimExpr).all isPureDimExpr = true := by
    simp [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, isPureExpr, hpCol]
  simp only [stmtSyncWellFormed, isPureExpr, hDims, Bool.and_true, Bool.true_and]
  refine stmtSyncWellFormed_mkBlock fun st hst => ?_
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with (hm | hm) | (rfl | rfl)
  · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩
    simp only [stmtSyncWellFormed, isSyncCheckExpr, Bool.or_eq_true]
    exact Or.inr (by simp only [isSemIntrinsic, Bool.true_and, isPureExprOptList, isPureExpr, Bool.and_true]; exact isPureExpr_semPtrExpr rfl rfl)
  · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩
    simp only [stmtSyncWellFormed, isSyncCheckExpr, Bool.or_eq_true]
    exact Or.inr (by simp only [isSemIntrinsic, Bool.true_and, isPureExprOptList, isPureExpr, Bool.and_true]; exact isPureExpr_semPtrExpr rfl rfl)
  · simp only [stmtSyncWellFormed, isPureExpr, isPureIntervalExpr, isPureOptExpr, hpNum, Bool.and_true, Bool.true_and]
    refine stmtSyncWellFormed_mkBlock fun st' hst' => ?_
    rcases List.mem_map.mp hst' with ⟨_, _, rfl⟩
    simp only [stmtSyncWellFormed, isSyncCheckExpr, Bool.or_eq_true]
    exact Or.inr (by simp only [isSemIntrinsic, Bool.true_and, isPureExprOptList, isPureExpr, Bool.and_true]; exact isPureExpr_semPtrExpr rfl rfl)
  · exact hLoop

private theorem foldr_syncWellFormed {α : Type _} {f : α → Stmt → Stmt} {xs : List α} {b : Stmt}
    (hf : ∀ a ∈ xs, ∀ s, stmtSyncWellFormed s = true → stmtSyncWellFormed (f a s) = true)
    (hb : stmtSyncWellFormed b = true) :
    stmtSyncWellFormed (xs.foldr f b) = true := by
  induction xs with
  | nil => exact hb
  | cons a rest ih => exact hf a List.mem_cons_self _ (ih fun x hx => hf x (List.mem_cons_of_mem _ hx))

theorem makeLoop_syncWellFormed {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) :
    ∀ (fuel : Nat) (r : LoopRef), r < spec.loops.size → stmtSyncWellFormed (makeLoop al fuel r) = true
  | 0, _, _ => rfl
  | fuel + 1, r, hrLt => by
    have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
    unfold makeLoop; dsimp only
    set itemStmts := (al.ap.resolved.scopeItems r).map fun item => match item with
      | .directFunc fid => match al.ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
      | .childLoop childRef => makeLoop al fuel childRef
    have hItems : ∀ s ∈ itemStmts, stmtSyncWellFormed s = true := by
      intro s hs; obtain ⟨item, hItem, rfl⟩ := List.mem_map.mp hs
      cases item with
      | directFunc fid =>
        dsimp only
        cases hsf : al.ap.findSanFunc? fid with
        | none => rfl
        | some sf => exact stmtSyncWellFormed_of_pureSeq.1 _ (emitFunc_isPureSeq hal (List.mem_of_find?_eq_some hsf))
      | childLoop childRef =>
        exact makeLoop_syncWellFormed hal fuel childRef (hv.scopeItems_sound r hrLt (.childLoop childRef) hItem).2.1
    have hDeclOwned : ∀ n ∈ sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r),
        ∀ s, stmtSyncWellFormed s = true → stmtSyncWellFormed (emitBufferDecl al n s) = true := by
      intro n hn s hs
      obtain ⟨hMem, hIn, hOut, _, hSt⟩ := mem_sortOwnedNodes_props hn
      exact emitBufferDecl_syncWellFormed hal hMem (hSt ▸ hrLt) hIn hOut hs
    by_cases hr0 : r = 0
    · subst hr0; simp only [beq_self_eq_true, ↓reduceIte]
      exact foldr_syncWellFormed hDeclOwned (stmtSyncWellFormed_mkBlock hItems)
    · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      obtain ⟨sa, sfi, sci, hFind, hSfi, hSci, hScCV⟩ := hf.scopeConcs_complete r hr1 hrLt
      obtain ⟨_, _, hScV⟩ := ha.scopeValid_of_find hr1 hrLt hFind
      have hSFV := hf.scopeFoldValid hr1 hrLt hSfi
      have hEffMW : al.folded.effectiveMaxWorkersAt r = sci.effectiveMaxWorkers := by
        unfold FoldedPipeline.effectiveMaxWorkersAt; rw [hSci]
      simp only [beq_false_of_ne hr0, Bool.false_eq_true, ↓reduceIte, hFind, hSfi, hSci, hEffMW]
      have hpStep : isPureExpr sa.step = true := hScV.step_safe.1
      have hpLB : isPureIntervalExpr sfi.loopBounds = true := isPureIntervalExpr_of_safe hSFV.loopBounds_safe
      have hpMin : isPureExpr (sfi.loopBounds.min.getD (.const 0)) = true := by
        cases hm : sfi.loopBounds.min with | none => rfl | some e => exact (hSFV.loopBounds_safe.1 e hm).1
      have hpMax : isPureExpr (sfi.loopBounds.max.getD (.const 0)) = true := by
        cases hM : sfi.loopBounds.max with | none => rfl | some e => exact (hSFV.loopBounds_safe.2 e hM).1
      set body0 := if 2 ≤ sci.syncStages then match sci.semSym? with
          | some semSym => Stmt.mkBlock (((partitionSyncStages sci.syncStages itemStmts).zipIdx).map fun (stgs, s) =>
              emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
          | none => Stmt.mkBlock itemStmts else Stmt.mkBlock itemStmts
      have hBody0 : stmtSyncWellFormed body0 = true := by
        dsimp only [body0]
        split; swap; · exact stmtSyncWellFormed_mkBlock hItems
        cases sci.semSym? with
        | none => exact stmtSyncWellFormed_mkBlock hItems
        | some semSym =>
          refine stmtSyncWellFormed_mkBlock fun st hst => ?_
          obtain ⟨⟨stgs, s⟩, hm, rfl⟩ := List.mem_map.mp hst
          refine emitSyncStage_syncWellFormed hpMin hpStep sci.syncStages s fun u hu => hItems u ?_
          have hFlat : u ∈ (partitionSyncStages sci.syncStages itemStmts).flatten :=
            List.mem_flatten.mpr ⟨stgs, mem_of_mem_zipIdx hm, hu⟩
          rwa [partitionSyncStages_flatten (by omega)] at hFlat
      set body1 := (sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) body0
      have hBody1 : stmtSyncWellFormed body1 = true := foldr_syncWellFormed hDeclOwned hBody0
      set body2 := emitLoopCrops al r body1
      have hBody2 : stmtSyncWellFormed body2 = true := emitLoopCrops_syncWellFormed hal hrLt hBody1
      set body3 := (al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) body2
      have hBody3 : stmtSyncWellFormed body3 = true :=
        foldr_syncWellFormed (fun _ _ _ hs => by
          simp [stmtSyncWellFormed, isPureIntervalExpr, isPureOptExpr, Expr.sub, Expr.add, isPureExpr, hpStep, hs]) hBody2
      set loopStmt : Stmt := .loop sa.loopVar sci.effectiveMaxWorkers sfi.loopBounds (some sa.step) body3
      have hLoop : stmtSyncWellFormed loopStmt = true := by
        simp [loopStmt, stmtSyncWellFormed, hScCV.effectiveMaxWorkers_safe.1, hpLB, isPureOptExpr, hpStep, hBody3]
      have hSync : stmtSyncWellFormed (emitSyncBuffers sci sa sfi loopStmt) = true :=
        emitSyncBuffers_syncWellFormed hpMin hpMax hpStep hLoop
      have hOMV : stmtSyncWellFormed (match sfi.origMinVar? with
          | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] (emitSyncBuffers sci sa sfi loopStmt) false false none
          | none => emitSyncBuffers sci sa sfi loopStmt) = true := by
        cases sfi.origMinVar? with
        | none => exact hSync
        | some mv => simp [stmtSyncWellFormed, isPureExprLets, hpMin, hSync]
      split
      · exact hOMV
      · refine stmtSyncWellFormed_mkBlock fun st hst => ?_
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hst
        rcases hst with rfl | rfl
        · simp [stmtSyncWellFormed, isSyncCheckExpr, Expr.lt, isPureExpr, hpStep]
        · exact hOMV

theorem emitRawPipeline_syncWellFormed {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) :
    stmtSyncWellFormed (emitRawPipeline al).body = true := by
  have ha := hal.folded_valid.base_valid; have hv := ha.resolved_valid
  have hWrapChecks : ∀ {cs : List Stmt} {b : Stmt},
      (∀ s ∈ cs, ∃ c, s = .check c ∧ isPureExpr c = true) → stmtSyncWellFormed b = true →
      stmtSyncWellFormed (if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) = true := by
    intro cs b hC hb; split; · exact hb
    refine stmtSyncWellFormed_mkBlock fun s hs => ?_
    simp only [List.mem_append, List.mem_singleton] at hs
    rcases hs with h1 | rfl
    · obtain ⟨c, rfl, hp⟩ := hC s h1; simp [stmtSyncWellFormed, isSyncCheckExpr, hp]
    · exact hb
  have hOptChecks : ∀ {p : Bool} {cs : List Stmt} {b : Stmt},
      (∀ s ∈ cs, ∃ c, s = .check c ∧ isPureExpr c = true) → stmtSyncWellFormed b = true →
      stmtSyncWellFormed (if p then b else if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) = true := by
    intro p cs b hC hb; split
    · exact hb
    · exact hWrapChecks hC hb
  set s0 := makeLoop al (al.ap.spec.loops.size + 1) 0
  have hS0 : stmtSyncWellFormed s0 = true :=
    makeLoop_syncWellFormed hal (al.ap.spec.loops.size + 1) 0 (Nat.zero_lt_succ _)
  set s0' := emitExtOutAliasClones al s0
  have hS0' : stmtSyncWellFormed s0' = true := by
    dsimp only [s0']; unfold emitExtOutAliasClones
    exact foldr_syncWellFormed (fun _ _ _ hs => by dsimp only; split <;> exact hs) hS0
  set s0'' := emitAliasCropChecks al s0'
  have hS0'' : stmtSyncWellFormed s0'' = true := by
    dsimp only [s0'']; unfold emitAliasCropChecks; dsimp only
    refine hWrapChecks (fun s hs => ?_) hS0'
    obtain ⟨⟨_, _, tr⟩, _, hTr⟩ := List.mem_flatMap.mp hs; dsimp only at hTr
    cases hsf : al.ap.findSanFunc? tr.copyFunc <;> simp [hsf] at hTr; rename_i sf
    cases hsi : sf.inputs[tr.inputIdx]? <;> simp [hsi] at hTr; rename_i sinp
    have hSfP := ha.sanFuncs_props sf (List.mem_of_find?_eq_some hsf)
    have hkLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hsi).1; have := hSfP.inputs_len; omega
    have hIP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hsi (List.getElem?_eq_getElem hkLt)
    rcases hTr with ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheck (boxSafe_true_of_scope hIP.outputCrop_safe)⟩
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheck (boxSafe_true_of_scope hIP.inputCrop_safe)⟩
  set s1 := emitExtCopyCoverChecks al.ap s0''
  have hS1 : stmtSyncWellFormed s1 = true := by
    dsimp only [s1]; rw [emitExtCopyCoverChecks_eq]; exact hWrapChecks (extCopyCoverChecks_pure ha) hS0''
  set s2 := addInputChecks al.ap s1
  have hS2 : stmtSyncWellFormed s2 = true := by
    dsimp only [s2]; unfold addInputChecks; refine hOptChecks (fun s hs => ?_) hS1
    obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hs
    cases hRq : getBoxAssoc al.ap.rootReqBounds v with | none => simp [hRq] at hsV | some rqBox =>
    rw [hRq] at hsV; obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp hsV
    obtain ⟨b, hfb, _⟩ := hv.inputs_valid v (ha.spec_eq ▸ hvIn)
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    obtain ⟨rqBox', hRq', _, hSafe, _⟩ := ha.rootReqBounds_extOrConst b hbMem.1 (Or.inl (hbMem.2 ▸ ha.spec_eq ▸ hvIn))
    rw [hbMem.2, hRq, Option.some.injEq] at hRq'; subst rqBox'
    have hIvS := intervalSafe_true_of_scope (hSafe iv (mem_of_mem_zipIdx hmem))
    refine ⟨_, rfl, ?_⟩
    simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
    exact ⟨isPureExpr_intervalEmptyGuardExpr hIvS,
      by cases hm : iv.min with | none => rfl | some e => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 e hm).1],
      by cases hM : iv.max with | none => rfl | some e => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 e hM).1]⟩
  set s3 := defineConstants al.ap s2
  have hS3 : stmtSyncWellFormed s3 = true := by
    dsimp only [s3]; unfold defineConstants; dsimp only; split; · exact hS2
    simp only [stmtSyncWellFormed, hS2, Bool.and_true]
    exact isPureExprLets_of_forall' fun p hp => by
      obtain ⟨b, _, hEq⟩ := List.mem_filterMap.mp hp
      cases hb : b.constant <;> simp [hb] at hEq; rcases hEq with ⟨_, rfl⟩; rfl
  set s4 := defineHoistedScalars al.ap s3
  have hS4 : stmtSyncWellFormed s4 = true := by
    dsimp only [s4]; unfold defineHoistedScalars; split; · exact hS3
    simp only [stmtSyncWellFormed, hS3, Bool.and_true]
    exact isPureExprLets_of_forall' fun p hp => by
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
      simp [Expr.add, isPureExpr, (ha.hoisted_ids_range q hq).2.2.1.1]
  set s5 := al.ap.sanitizer.defineReplacements s4
  have hS5 : stmtSyncWellFormed s5 = true := by
    dsimp only [s5]; unfold Sanitizer.defineReplacements; split; · exact hS4
    simp only [stmtSyncWellFormed, hS4, Bool.and_true]
    exact isPureExprLets_of_forall' fun p hp => (ha.san_wf.repl_bounds p hp).2.2.1
  set s6 := if al.ap.spec.options.noChecks then s5 else
    let cs := (al.ap.spec.inputs.flatMap fun v => checkBufferConstraintStmts al.ap.spec v false) ++
      (al.ap.spec.outputs.flatMap fun v => checkBufferConstraintStmts al.ap.spec v true)
    if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
  have hS6 : stmtSyncWellFormed s6 = true := by
    dsimp only [s6]; refine hOptChecks (fun s hs => ?_) hS5
    rcases List.mem_append.mp hs with h1 | h2
    · obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp h1
      exact checkBufferConstraintStmts_pure hv (List.mem_append_left _ (ha.spec_eq ▸ hvIn)) false s (ha.spec_eq ▸ hsV)
    · obtain ⟨v, hvOut, hsV⟩ := List.mem_flatMap.mp h2
      exact checkBufferConstraintStmts_pure hv (List.mem_append_right _ (ha.spec_eq ▸ hvOut)) true s (ha.spec_eq ▸ hsV)
  set s7 := defineSpecLets al.ap.spec s6
  have hS7 : stmtSyncWellFormed s7 = true := by
    dsimp only [s7]; unfold defineSpecLets; split; · exact hS6
    simp only [stmtSyncWellFormed, hS6, Bool.and_true]
    exact isPureExprLets_of_forall' fun p hp => hv.lets_pure p (ha.spec_eq ▸ hp)
  unfold emitRawPipeline; dsimp only
  exact hOptChecks (fun s hs => let ⟨v, _, hsV⟩ := List.mem_flatMap.mp hs; checkBufferStmts_pure al.ap.spec v s hsV) hS7

theorem aliasInPlace_syncWellFormed {spec : PipelineSpec} {s : Stmt} (h : stmtSyncWellFormed s = true) :
    stmtSyncWellFormed (aliasInPlace s) = true := by
  unfold aliasInPlace; split
  · rename_i hP; exact stmtSyncWellFormed_of_pureSeq.1 _ ((aliasInPlaceLoop_preserves spec (countAllocates s) s).2.1 hP)
  · exact h

theorem lowerCopyStmt_isPureSeq (copyOp : Option CopyOpId)
    (src : Var) (srcX : List Expr) (dst : Var) (hp : isPureExprList srcX = true) :
    ∀ (dstX : List Var) (pad? : Option Var) (nxt : Nat),
      stmtIsPureSeq (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 = true
  | [], _, _ => by unfold lowerCopyStmt; split <;> simpa [stmtIsPureSeq]
  | _ :: restX, pad?, nxt => by
    rw [lowerCopyStmt]; split; · simpa [stmtIsPureSeq]
    dsimp only; split; · simpa [stmtIsPureSeq]
    cases pad? with
    | none =>
      simpa [stmtIsPureSeq, Stmt.loopSerial, isPureIntervalExpr, isPureOptExpr, isPureExpr] using
        lowerCopyStmt_isPureSeq copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ hp restX none (nxt + 2)
    | some _ =>
      simpa [stmtIsPureSeq, Stmt.loopSerial, isPureIntervalExpr, isPureOptExpr, isPureExpr] using
        lowerCopyStmt_isPureSeq copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ hp restX (some ⟨nxt + 3⟩) (nxt + 4)

theorem implementCopies_isPureSeq {s : Stmt} {startVarId : Nat}
    (h : stmtIsPureSeq s = true) : stmtIsPureSeq (implementCopies s startVarId) = true := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ nxt, stmtIsPureSeq s = true → stmtIsPureSeq (implementCopiesAux s nxt).1 = true) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ nxt, stmtListIsPureSeq ss = true → stmtListIsPureSeq (implementCopiesListAux ss nxt).1 = true) from
    (this (sizeOf s)).1 s le_rfl startVarId h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle nxt hP
      cases s with
      | nop | callStmt _ _ _ _ _ | check _ => exact hP
      | async _ _ _ => simp [stmtIsPureSeq] at hP
      | copyStmt copyOp src srcX dst dstX pad? => exact lowerCopyStmt_isPureSeq copyOp src srcX dst hP dstX pad? nxt
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl nxt hP
      | letStmt _ body _ _ _ | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [implementCopiesAux, stmtIsPureSeq, Bool.and_eq_true] at hP ⊢
        exact ⟨hP.1, (ih _ (by simp at hle; omega)).1 body le_rfl nxt hP.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl nxt hP
    · intro ss hle nxt hP
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [implementCopiesListAux, stmtListIsPureSeq, Bool.and_eq_true] at hP ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl nxt hP.1,
               (ih _ (by simp at hle; omega)).2 rest le_rfl (implementCopiesAux s nxt).2 hP.2⟩

/-- Bundled syntactic invariants of `preWrapPipe` produced by `buildPipeline`. -/
structure PreWrapProps (spec : PipelineSpec) (al : AliasedPipeline) (preWrapPipe : Pipeline) : Prop where
  syncWF : stmtSyncWellFormed preWrapPipe.body = true
  noClosures : stmtHasNoClosures preWrapPipe.body = true
  allCalls : AllCallsInSpec spec preWrapPipe.body

theorem preWrapPipe_props {spec : PipelineSpec} {al : AliasedPipeline} (hal : AliasedValid spec al) :
    let rawBody := (emitRawPipeline al).body
    let s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
    let nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
    PreWrapProps spec al { emitRawPipeline al with body := implementCopies s1 nextId } := by
  dsimp only
  have hW0 := emitRawPipeline_syncWellFormed hal
  have hNC0 := emitRawPipeline_hasNoClosures al
  have hC0 := emitRawPipeline_allCallsInSpec hal
  have hW1 : stmtSyncWellFormed (if spec.options.noAliasBuffers then (emitRawPipeline al).body else aliasInPlace (emitRawPipeline al).body) = true := by
    split
    · exact hW0
    · exact aliasInPlace_syncWellFormed (spec := spec) hW0
  have hNC1 : stmtHasNoClosures (if spec.options.noAliasBuffers then (emitRawPipeline al).body else aliasInPlace (emitRawPipeline al).body) = true := by
    split
    · exact hNC0
    · exact aliasInPlace_hasNoClosures hNC0
  have hC1 : AllCallsInSpec spec (if spec.options.noAliasBuffers then (emitRawPipeline al).body else aliasInPlace (emitRawPipeline al).body) := by
    split
    · exact hC0
    · exact (aliasInPlace_preserves spec _).2.2.2 hC0
  exact ⟨implementCopies_syncWellFormed hW1, implementCopies_hasNoClosures hNC1, implementCopies_allCallsInSpec hC1⟩

end SyntacticProps

/-! ### Section 2: Splitting a Trace at Its First Parallel Loop Spawn & Join -/

section FirstParSplit

private theorem noFailStep_nonPar_preserves_tasks_len {opEnv : OpEnv} {tid : TaskId}
    {cs cs' : ConcState} (h : NoFailStep opEnv tid false cs cs') :
    cs'.tasks.length = cs.tasks.length ∧ tid.id < cs.tasks.length := by
  cases h <;> rename_i hAt <;> exact ⟨by simp [ConcState.setTask, ConcState.freeOnShared], (List.getElem?_eq_some_iff.mp hAt).1⟩

theorem noFailTrace_par0_singleton {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {cs₀ cs₁ : ConcState} (hLen : cs₀.tasks.length = 1) (hPar0 : parCount steps = 0)
    (hTr : NoFailTrace opEnv steps cs₀ cs₁) :
    (∀ p ∈ steps, p = (⟨0⟩, false)) ∧ cs₁.tasks.length = 1 := by
  induction hTr with
  | nil _ => exact ⟨(fun _ h => nomatch h), hLen⟩
  | @cons tid isPar rest csA csB csC hStep hRest ih =>
    simp only [parCount, List.countP_cons] at hPar0
    have hIsF : isPar = false := by cases isPar <;> simp at hPar0 ⊢
    subst hIsF
    obtain ⟨hLenB, hTidLt⟩ := noFailStep_nonPar_preserves_tasks_len hStep
    have hTid0 : tid = ⟨0⟩ := by cases tid; simp only [TaskId.mk.injEq]; dsimp only at hTidLt; omega
    obtain ⟨hAll, hEndLen⟩ := ih (hLenB.trans hLen) (by simpa [parCount] using hPar0)
    refine ⟨fun p hp => ?_, hEndLen⟩
    rcases List.mem_cons.mp hp with rfl | hR
    · exact Prod.ext hTid0 rfl
    · exact hAll p hR

private theorem noFailStep_ne_zero_preserves_task0 {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hNe : tid ≠ ⟨0⟩) (hStep : NoFailStep opEnv tid isPar cs cs') :
    cs'.tasks[0]? = cs.tasks[0]? := by
  have hNeId : tid.id ≠ 0 := fun h => hNe (by cases tid; simp_all)
  cases hStep with
  | step_loop_parallel hAt _ _ _ _ _ _ =>
    have hPos : 0 < cs.tasks.length := by have := (List.getElem?_eq_some_iff.mp hAt).1; omega
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
    rw [List.getElem?_set_ne hNeId, List.getElem?_append_left hPos]
  | ret_freeOnExit _ =>
    simp only [ConcState.freeOnShared, ConcState.setTask]
    exact List.getElem?_set_ne hNeId
  | _ =>
    simp only [ConcState.setTask]
    exact List.getElem?_set_ne hNeId

private theorem split_first_task0_step {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {cs₀ csEnd : ConcState} {ts0 : TaskStatus}
    (hAt0 : cs₀.tasks[0]? = some ts0) (hEndNe : csEnd.tasks[0]? ≠ some ts0)
    (hTr : NoFailTrace opEnv steps cs₀ csEnd) :
    ∃ (midSteps : List (TaskId × Bool)) (isPar : Bool) (postSteps : List (TaskId × Bool))
      (csExit csPost : ConcState),
      steps = midSteps ++ (⟨0⟩, isPar) :: postSteps ∧
      (∀ p ∈ midSteps, p.1 ≠ ⟨0⟩) ∧
      NoFailTrace opEnv midSteps cs₀ csExit ∧
      csExit.tasks[0]? = some ts0 ∧
      NoFailStep opEnv ⟨0⟩ isPar csExit csPost ∧
      NoFailTrace opEnv postSteps csPost csEnd := by
  induction hTr with
  | nil _ => exact False.elim (hEndNe hAt0)
  | @cons tid isPar rest csA csB csC hStep hRest ih =>
    by_cases h0 : tid = ⟨0⟩
    · subst h0
      exact ⟨[], isPar, rest, csA, csB, rfl, (fun _ h => nomatch h), NoFailTrace.nil csA, hAt0, hStep, hRest⟩
    · have hAtB : csB.tasks[0]? = some ts0 := (noFailStep_ne_zero_preserves_task0 h0 hStep).trans hAt0
      obtain ⟨mid, isP, post, csEx, csP, hEq, hNo0, hMid, hExAt, hSt, hPost⟩ := ih hAtB hEndNe
      refine ⟨(tid, isPar) :: mid, isP, post, csEx, csP, by simp [hEq], fun p hp => ?_,
        .cons hStep hMid, hExAt, hSt, hPost⟩
      rcases List.mem_cons.mp hp with rfl | hM
      · exact h0
      · exact hNo0 p hM

/-- Decomposition of a trace starting from a single root task and ending with root `.done 0`
    at its first parallel loop spawn (`step_loop_parallel`) and matching `ret_joinLoop`. -/
structure FirstParSplit (opEnv : OpEnv) (steps : List (TaskId × Bool))
    (cs₀ csEnd : ConcState) : Type where
  stepsPre : List (TaskId × Bool)
  midSteps : List (TaskId × Bool)
  postSteps : List (TaskId × Bool)
  csPre : ConcState
  csExit : ConcState
  env : Env
  k : List KontFrame
  sym : Var
  maxWorkers : Expr
  bounds : IntervalExpr
  stepE? : Option Expr
  body : Stmt
  mw : Int
  step : Int
  iv : Interval
  iters : List Int
  sh₁ : RuntimeState
  sh₂ : RuntimeState
  sh₃ : RuntimeState
  steps_eq : steps = stepsPre ++ (⟨0⟩, true) :: (midSteps ++ (⟨0⟩, false) :: postSteps)
  pre_par0 : parCount stepsPre = 0
  par_lt : parCount midSteps + parCount postSteps < parCount steps
  trPre : NoFailTrace opEnv stepsPre cs₀ csPre
  csPre_tasks : csPre.tasks = [.running (.loop sym maxWorkers bounds stepE? body) env k]
  hMw : evalIntExpr opEnv.exprFns csPre.isTaskDone env csPre.shared maxWorkers = .ok (mw, sh₁)
  hBnd : evalIntervalExpr opEnv.exprFns csPre.isTaskDone env sh₁ bounds = .ok (iv, sh₂)
  hStp : evalOptIntExpr opEnv.exprFns csPre.isTaskDone env sh₂ stepE? 1 = .ok (step, sh₃)
  hIt : loopIters iv step = some iters
  hMwGt : mw > 1
  hItGt : iters.length > 1
  trMid : NoFailTrace opEnv midSteps (spawnParallelLoop csPre sh₃ ⟨0⟩ env k sym body iters) csExit
  mid_no0 : ∀ p ∈ midSteps, p.1 ≠ ⟨0⟩
  hAllDone : csExit.allDone ((List.range iters.length).map fun j => ⟨1 + j⟩) = true
  hFc : csExit.firstFailureCode ((List.range iters.length).map fun j => ⟨1 + j⟩) = 0
  trPost : NoFailTrace opEnv postSteps (csExit.setTask ⟨0⟩ (.returnOk k)) csEnd

theorem split_first_parallel_loop {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {cs₀ csEnd : ConcState}
    (hLen0 : cs₀.tasks.length = 1) (hEnd0 : csEnd.tasks[0]? = some (.done 0))
    (hParPos : 0 < parCount steps) (hTr : NoFailTrace opEnv steps cs₀ csEnd) :
    Nonempty (FirstParSplit opEnv steps cs₀ csEnd) := by
  suffices ∀ {st : List (TaskId × Bool)} {cA cE : ConcState},
      cA.tasks.length = 1 → cE.tasks[0]? = some (.done 0) → 0 < parCount st →
      NoFailTrace opEnv st cA cE → Nonempty (FirstParSplit opEnv st cA cE) from
    this hLen0 hEnd0 hParPos hTr
  intro st cA cE hLenA hEndE hPos hT
  induction hT with
  | nil _ => simp [parCount] at hPos
  | @cons tid isPar rest c0 c1 c2 hStep hRest ih =>
    cases isPar with
    | false =>
      obtain ⟨hLen1, _⟩ := noFailStep_nonPar_preserves_tasks_len hStep
      have hPosR : 0 < parCount rest := by simpa [parCount] using hPos
      obtain ⟨sp⟩ := ih (hLen1.trans hLenA) hEndE hPosR
      refine ⟨{ sp with
        stepsPre := (tid, false) :: sp.stepsPre
        steps_eq := by simp [sp.steps_eq]
        pre_par0 := by simpa [parCount] using sp.pre_par0
        par_lt := by have := sp.par_lt; simp only [parCount, List.countP_cons, Bool.false_eq_true, ↓reduceIte] at this ⊢; omega
        trPre := .cons hStep sp.trPre }⟩
    | true =>
      cases hStep with
      | @step_loop_parallel _ _ env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃ hAt hMw hBnd hStp hIt hMwGt hItGt =>
        have hTidLt := (List.getElem?_eq_some_iff.mp hAt).1
        have hTid0 : tid = ⟨0⟩ := by cases tid; simp only [TaskId.mk.injEq]; dsimp only at hTidLt; omega
        subst hTid0
        have hTasksEq : c0.tasks = [.running (.loop sym mwE bounds stepE? body) env k] := by
          cases hTs : c0.tasks with
          | nil => simp [hTs] at hLenA
          | cons a rs =>
            cases rs with
            | cons _ _ => simp [hTs] at hLenA
            | nil => simp [hTs] at hAt; subst a; rfl
        let csSpawn := spawnParallelLoop c0 sh₃ ⟨0⟩ env k sym body iters
        have hSpawn0 : csSpawn.tasks[0]? = some (.returnOk (.joinLoop ((List.range iters.length).map fun j => ⟨1 + j⟩) env :: k)) := by
          simp [csSpawn, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, hTasksEq]
        have hEndNe : c2.tasks[0]? ≠ some (.returnOk (.joinLoop ((List.range iters.length).map fun j => ⟨1 + j⟩) env :: k)) := by
          rw [hEndE]; intro hEq; cases hEq
        obtain ⟨mid, isP0, post, csEx, csP, hRestEq, hNo0, hMid, hEx0, hJoinStep, hPost⟩ :=
          split_first_task0_step hSpawn0 hEndNe hRest
        cases hJoinStep with
        | ret_joinLoop hJAt hAll hFc =>
          rw [hEx0, Option.some.injEq] at hJAt; cases hJAt
          refine ⟨⟨[], mid, post, c0, csEx, env, k, sym, mwE, bounds, stepE?, body, mw, step, iv, iters,
            sh₁, sh₂, sh₃, by simp [hRestEq], rfl, ?_, .nil c0, hTasksEq, hMw, hBnd, hStp, hIt, hMwGt, hItGt,
            hMid, hNo0, hAll, hFc, hPost⟩⟩
          simp [hRestEq, parCount, List.countP_append]
        | _ => rename_i hOther; rw [hEx0] at hOther; cases hOther

end FirstParSplit

end Slinky.Builder
