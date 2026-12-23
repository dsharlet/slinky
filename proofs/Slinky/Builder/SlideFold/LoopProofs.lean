/-
Single-loop sliding and storage-folding certification (slideAndFoldOneLoop_props).
-/

module

public import Slinky.Builder.SlideFold.StripAndCover

@[expose] public section

namespace Slinky.Builder

/-! ### Stage 3a Single-Loop & All-Loops Certification (`slideAndFold_valid`) -/

/-- `SanFuncsReady` reconstructed from `AnalyzedValid`. -/
theorem analyzedValid_sanFuncsReady {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) :
    SanFuncsReady spec ap.resolved ap.sanitizer ap.sanFuncs :=
  { nodup := ha.sanFuncs_nodup
    complete := ha.sanFuncs_complete
    mem_spec := fun sf hsf => (ha.sanFuncs_props sf hsf).orig_mem
    inputs_len := fun sf hsf => (ha.sanFuncs_props sf hsf).inputs_len
    inputs_safe := fun sf hsf i sinp inp hgi hgo => by
      have hp := (ha.sanFuncs_props sf hsf).inputProps i sinp inp hgi hgo
      exact ⟨hp.orig_eq, hp.bounds_len, hp.inputCrop_len, hp.outputSlice_len,
        hp.outputSlice_isSome, hp.inputCrop_safe, hp.bounds_safe⟩ }

theorem computeInputBounds_safe_withOMV {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {outBoxes : List BoxExpr}
    (hBoxes : ∀ ob ∈ outBoxes, BoxSafe (OkVarWithOMV ap r omvs) ob) :
    BoxSafe (OkVarWithOMV ap r omvs) (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) := by
  have hspec := ha.spec_eq; subst hspec
  have hAnc := LoopNest.root_ancestor ha.resolved_valid.tree_wf hr
  obtain ⟨_, hICSafe, hBSafe⟩ := sanFunc_input_safe (analyzedValid_sanFuncsReady ha) hsf hsinp
  refine computeInputBounds_safe hBoxes (fun iv hiv => ?_)
    (fun iv hiv => intervalSafe_mono (fun _ h => .inl (okVarAtScope_mono hAnc h)) (hICSafe iv hiv))
  obtain ⟨h1, h2⟩ := hBSafe iv hiv
  exact ⟨fun e he => let ⟨hp, hnb, hvs⟩ := h1 e he; ⟨hp, hnb, fun v hvm _ => .inl (okVarAtScope_mono hAnc (hvs v hvm))⟩,
         fun e he => let ⟨hp, hnb, hvs⟩ := h2 e he; ⟨hp, hnb, fun v hvm _ => .inl (okVarAtScope_mono hAnc (hvs v hvm))⟩⟩

/-- Finalized `bufFolds` invariant across completed loops `1 .. maxRef`. -/
def PrevBufFoldsInv (ap : AnalyzedPipeline) (maxRef : LoopRef)
    (sfiAt : LoopRef → Option ScopeFoldInfo)
    (rawAt : LoopRef → Var → Option BoxExpr)
    (omvsAt : LoopRef → List (LoopRef × Var))
    (bfs : List BufferFoldInfo) : Prop :=
  bfs.map (·.sym) = ap.spec.buffers.map (·.sym) ∧
  ∀ b ∈ ap.spec.buffers, ∃ bf, findBufFoldList? bfs b.sym = some bf ∧
    bf.sym = b.sym ∧
    bf.foldFactors.length = b.dims.length ∧
    ((b.sym ∈ ap.spec.inputs ∨ b.sym ∈ ap.spec.outputs ∨ b.constant.isSome = true) →
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧
      bf.slideInfo? = none) ∧
    ((ap.spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
    (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
      1 ≤ fi.loopRef ∧ fi.loopRef ≤ maxRef ∧
      DimFoldValidAt ap rawAt omvsAt b d fi ∧
      ∀ si, bf.slideInfo? = some si → ap.spec.loops.Ancestor fi.loopRef si.loopRef) ∧
    (∀ si, bf.slideInfo? = some si →
      1 ≤ si.loopRef ∧ si.loopRef ≤ maxRef ∧
      SlideValidAt ap sfiAt omvsAt b si)

/-! ### Private Contexts, Shared Invariants, and Decomposed Helpers -/

section LoopProofHelpers

private theorem boxSafe_mono {P Q : Var → Prop} (hPQ : ∀ v, P v → Q v) {box : BoxExpr} (h : BoxSafe P box) : BoxSafe Q box :=
  fun iv hiv => intervalSafe_mono hPQ (h iv hiv)

private theorem list_foldl_pref_inv {α β : Type} (Q : List α → β → Prop) (g : β → α → β) (xs : List α) (init : β) (h0 : Q [] init)
    (hSt : ∀ pre x suf acc, xs = pre ++ x :: suf → Q pre acc → Q (pre ++ [x]) (g acc x)) : Q xs (xs.foldl g init) := by
  suffices ∀ (pre suf : List α) (acc : β), Q pre acc → (∀ p x s a, pre ++ suf = p ++ x :: s → Q p a → Q (p ++ [x]) (g a x)) → Q (pre ++ suf) (suf.foldl g acc) by
    simpa using this [] xs init h0 (fun p x s a h => hSt p x s a (by simpa using h))
  intro pre suf; induction suf generalizing pre with
  | nil => intro acc hQ _; simpa using hQ
  | cons x rest ih => intro acc hQ hS; simpa [List.append_assoc] using ih (pre ++ [x]) (g acc x) (hS pre x rest acc rfl hQ) (fun p y s a h => hS p y s a (by simpa [List.append_assoc] using h))

private structure LoopCtx where
  ap : AnalyzedPipeline
  sa : ScopeAnalysis
  parRaw : List (Var × BoxExpr)
  parCur : List (Var × BoxExpr)
  ancOMV : List (LoopRef × Var)
  prevSfiAt : LoopRef → Option ScopeFoldInfo
  prevRawAt : LoopRef → Var → Option BoxExpr
  prevOmvsAt : LoopRef → List (LoopRef × Var)
  bufFolds0 : List BufferFoldInfo
  nextVarId0 : Nat
  ha : AnalyzedValid ap.spec ap
  hr1 : 1 ≤ sa.ref
  hrLt : sa.ref < ap.spec.loops.size
  hFindSa : ap.findScope? sa.ref = some sa
  hNxt0Ge : ap.nextVarId ≤ nextVarId0
  hAncRange : ∀ p ∈ ancOMV, ap.nextVarId ≤ p.2.id ∧ p.2.id < nextVarId0
  hAncLtR : ∀ p ∈ ancOMV, p.1 < sa.ref
  hAncAnc : ∀ p ∈ ancOMV, ap.spec.loops.Ancestor p.1 (ap.spec.loops.parentOf sa.ref)
  hParComplete : ∀ b ∈ ap.spec.buffers, ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
    pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧
    BoxSafe (OkVarWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV) pRaw ∧ BoxSafe (OkVarWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV) pCur ∧
    (b.sym ∉ ap.spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true ∧ ∀ fnEnv env, BoxEvalCovers fnEnv env pCur pRaw)
  hParNoSlideEq : ∀ b ∈ ap.spec.buffers,
    (∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef (ap.spec.loops.parentOf sa.ref)) →
    getBoxAssoc parCur b.sym = getBoxAssoc parRaw b.sym
  hPrevBufs : PrevBufFoldsInv ap (sa.ref - 1) prevSfiAt prevRawAt prevOmvsAt bufFolds0

namespace LoopCtx
private abbrev r (C : LoopCtx) : LoopRef := C.sa.ref
private abbrev par (C : LoopCtx) : LoopRef := C.ap.spec.loops.parentOf C.sa.ref
private abbrev crops (C : LoopCtx) : List (Var × Nat) := C.ap.resolved.loopCrops C.sa.ref
private abbrev loopFuncs (C : LoopCtx) : List FuncId := C.ap.resolved.loopFuncs C.sa.ref
private abbrev hv (C : LoopCtx) := C.ha.resolved_valid
private abbrev hsfr (C : LoopCtx) := analyzedValid_sanFuncsReady C.ha
private abbrev omv (C : LoopCtx) (o : Option Var) : List (LoopRef × Var) := match o with | some mv => (C.r, mv) :: C.ancOMV | none => C.ancOMV
private abbrev tile (C : LoopCtx) : IntervalExpr := ⟨some (.var C.sa.loopVar), some (.sub (.add (.var C.sa.loopVar) C.sa.step) (.const 1))⟩
private def finPred (C : LoopCtx) (done : List FuncId) (v : Var) : Prop :=
  ∃ fid' ∈ done, ∃ sf', C.ap.findSanFunc? fid' = some sf' ∧ ∃ o ∈ sf'.orig.outputs, o.buffer = v
private abbrev untouched (C : LoopCtx) (done : List FuncId) (v : Var) : Prop :=
  v ∈ C.ap.spec.outputs ∨ (∃ d, (v, d) ∈ C.crops) ∨ ¬ C.finPred done v
private theorem hLvEq (C : LoopCtx) : C.sa.loopVar = C.ap.resolved.loopVar C.r := by obtain ⟨_, _, h⟩ := C.ha.scopeValid_of_find C.hr1 C.hrLt C.hFindSa; exact h.loopVar_eq
private theorem hStepSafe (C : LoopCtx) : ExprSafe (OkVarAtScope C.ap.spec C.ap.resolved C.ap.sanitizer 0) C.sa.step := by obtain ⟨_, _, h⟩ := C.ha.scopeValid_of_find C.hr1 C.hrLt C.hFindSa; exact h.step_safe
private theorem hParAnc (C : LoopCtx) : C.ap.spec.loops.Ancestor C.par C.r := LoopNest.Ancestor.step (Nat.ne_of_gt C.hr1) (LoopNest.Ancestor.refl _)
private theorem hParLt (C : LoopCtx) : C.par < C.r := LoopNest.parentOf_lt C.hv.tree_wf (Nat.ne_of_gt C.hr1) C.hrLt
private theorem hLFEq (C : LoopCtx) : C.loopFuncs = C.ap.resolved.order.filter (fun fid => C.ap.spec.loops.isAncestor C.r (C.ap.resolved.computeAt fid)) := C.hv.loopFuncs_eq C.r C.hrLt
private theorem hLFNodup (C : LoopCtx) : C.loopFuncs.Nodup := by rw [C.hLFEq]; exact C.hv.order_nodup.filter _
private theorem anyTiled_iff (C : LoopCtx) (v : Var) : C.crops.any (fun p => p.1 == v) = true ↔ ∃ d, (v, d) ∈ C.crops := by
  rw [List.any_eq_true]; exact ⟨fun ⟨⟨_, d⟩, hm, he⟩ => ⟨d, beq_iff_eq.mp he ▸ hm⟩, fun ⟨d, hm⟩ => ⟨(v, d), hm, beq_self_eq_true v⟩⟩
private theorem buf_eq_of_sym (C : LoopCtx) {b₁ b₂ : BufferExpr} (h1 : b₁ ∈ C.ap.spec.buffers) (h2 : b₂ ∈ C.ap.spec.buffers) (heq : b₁.sym = b₂.sym) : b₁ = b₂ :=
  Option.some.inj (((findBuffer?_eq_some_iff C.hv.buf_syms_nodup).mpr ⟨h1, heq⟩).symm.trans ((findBuffer?_eq_some_iff C.hv.buf_syms_nodup).mpr ⟨h2, rfl⟩))
private theorem not_in_of_out (C : LoopCtx) {f : Func} {o : FuncOutput} {b : BufferExpr} (hf : f ∈ C.ap.spec.funcs) (ho : o ∈ f.outputs) (hs : b.sym = o.buffer) : b.sym ∉ C.ap.spec.inputs :=
  fun hi => let ⟨_, _, _, hNoP⟩ := C.hv.inputs_valid b.sym hi; hNoP f hf o ho hs.symm
private theorem not_const_of_out (C : LoopCtx) {f : Func} {o : FuncOutput} {b : BufferExpr} (hb : b ∈ C.ap.spec.buffers) (hf : f ∈ C.ap.spec.funcs) (ho : o ∈ f.outputs) (hs : b.sym = o.buffer) : b.constant.isNone = true := by
  cases hC : b.constant with | none => rfl | some _ => exact absurd hs.symm ((C.hv.buffers_disjoint_args_lets b hb).2.2 (by simp [hC]) f hf o ho)
private theorem findSanFunc_spec (C : LoopCtx) {fid : FuncId} {sf : SanitizedFunc} (h : C.ap.findSanFunc? fid = some sf) : sf ∈ C.ap.sanFuncs ∧ sf.orig.id = fid ∧ sf.orig ∈ C.ap.spec.funcs :=
  let hm := List.mem_of_find?_eq_some h; ⟨hm, beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == fid) h), (C.ha.sanFuncs_props sf hm).orig_mem⟩
private theorem omv_sub (C : LoopCtx) {o₁ o₂ : Option Var} (h : ∀ mv, o₁ = some mv → o₂ = some mv) : ∀ p ∈ C.omv o₁, p ∈ C.omv o₂ := fun _ hp => by
  cases o₁ with | none => (cases o₂ with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp) | some mv => rw [h mv rfl]; exact hp
private theorem boxSafe_par_to_r (C : LoopCtx) (o : Option Var) {box : BoxExpr} (h : BoxSafe (OkVarWithOMV C.ap C.par C.ancOMV) box) : BoxSafe (OkVarWithOMV C.ap C.r (C.omv o)) box :=
  boxSafe_mono (fun _ => okVarWithOMV_mono C.hParAnc (C.omv_sub (o₁ := none) (by simp))) h
private theorem boxSafe_omv_mono (C : LoopCtx) {o₁ o₂ : Option Var} (h : ∀ mv, o₁ = some mv → o₂ = some mv) {box : BoxExpr} (hs : BoxSafe (OkVarWithOMV C.ap C.r (C.omv o₁)) box) : BoxSafe (OkVarWithOMV C.ap C.r (C.omv o₂)) box :=
  boxSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) (C.omv_sub h)) hs
private theorem tile_safe (C : LoopCtx) : IntervalSafe (OkVarWithOMV C.ap C.r C.ancOMV) C.tile := by
  have hLv : ExprSafe (OkVarWithOMV C.ap C.r C.ancOMV) (.var C.sa.loopVar) :=
    ⟨rfl, rfl, fun v hvm => by simp [exprMentionsVar] at hvm; subst hvm; exact .inl (C.hLvEq ▸ okVarAtScope_loopVar C.hv C.ha.san_wf C.ha.san_init C.hr1 C.hrLt)⟩
  have hSt : ExprSafe (OkVarWithOMV C.ap C.r C.ancOMV) C.sa.step := exprSafe_mono (fun _ h => .inl (okVarAtScope_mono (LoopNest.root_ancestor C.hv.tree_wf C.hrLt) h)) C.hStepSafe
  exact ⟨fun _ he => by simp at he; subst he; exact hLv, fun _ he => by simp at he; subst he; exact exprSafe_binOp (exprSafe_binOp hLv hSt) (exprSafe_const _ 1)⟩
private theorem finPred_mono (C : LoopCtx) {done : List FuncId} {fid : FuncId} {v : Var} (h : C.finPred done v) : C.finPred (done ++ [fid]) v :=
  let ⟨f', hf', sf', hfs, o', ho, heq⟩ := h; ⟨f', List.mem_append_left _ hf', sf', hfs, o', ho, heq⟩
end LoopCtx

/-- Pointwise per-buffer map invariants shared identically by `FoldStepInv`, `Step1Inv`, and `Step2Inv`. -/
private structure BufMapInv (C : LoopCtx) (omv? : Option Var) (rm cm : List (Var × BoxExpr)) (bfs : List BufferFoldInfo) (b : BufferExpr) : Prop where
  complete : ∃ rawB curB, getBoxAssoc rm b.sym = some rawB ∧ getBoxAssoc cm b.sym = some curB ∧ rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
    BoxSafe (OkVarWithOMV C.ap C.r (C.omv omv?)) rawB ∧ BoxSafe (OkVarWithOMV C.ap C.r (C.omv omv?)) curB ∧ (b.sym ∉ C.ap.spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)
  rel : ∀ pRaw pCur rawB curB, getBoxAssoc C.parRaw b.sym = some pRaw → getBoxAssoc C.parCur b.sym = some pCur → getBoxAssoc rm b.sym = some rawB → getBoxAssoc cm b.sym = some curB →
    (b.sym ∉ C.ap.spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env rawB pRaw ∧ BoxEvalCovers fnEnv env curB rawB ∧ BoxEvalCovers fnEnv env curB pCur) ∧
    ((∀ bf si, findBufFoldList? bfs b.sym = some bf → bf.slideInfo? = some si → ¬ C.ap.spec.loops.Ancestor si.loopRef C.r) → curB = rawB) ∧
    (b.sym ∉ C.ap.spec.inputs → ∀ bf si, findBufFoldList? C.bufFolds0 b.sym = some bf → bf.slideInfo? = some si → C.ap.spec.loops.Ancestor si.loopRef C.r →
      ∀ fnEnv env eRaw eParCur eCur, evalPureBox fnEnv env rawB = .ok eRaw → evalPureBox fnEnv env pCur = .ok eParCur → evalPureBox fnEnv env curB = .ok eCur →
        ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔ MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c) ∧
    (b.sym ∉ C.ap.spec.outputs → b.constant.isNone = true → (∀ dim, (b.sym, dim) ∉ C.crops) → (∀ g ∈ C.ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
      (rawB = pRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
      (curB = pCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨ curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) pCur))

private theorem BufMapInv.of_agree {C : LoopCtx} {omv1 omv2 : Option Var} {rm1 cm1 rm2 cm2 : List (Var × BoxExpr)} {bfs1 bfs2 : List BufferFoldInfo} {b : BufferExpr}
    (h : BufMapInv C omv1 rm1 cm1 bfs1 b) (hO : ∀ mv, omv1 = some mv → omv2 = some mv) (hR : getBoxAssoc rm2 b.sym = getBoxAssoc rm1 b.sym)
    (hC : getBoxAssoc cm2 b.sym = getBoxAssoc cm1 b.sym) (hB : findBufFoldList? bfs2 b.sym = findBufFoldList? bfs1 b.sym) : BufMapInv C omv2 rm2 cm2 bfs2 b :=
  ⟨let ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩ := h.complete; ⟨rB, cB, hR.trans h1, hC.trans h2, h3, h4, C.boxSafe_omv_mono hO h5, C.boxSafe_omv_mono hO h6, h7⟩,
   fun pR pC rB cB hpR hpC hrB hcB => let ⟨c1, c2, c3, c4⟩ := h.rel pR pC rB cB hpR hpC (hR ▸ hrB) (hC ▸ hcB)
    ⟨c1, fun hNS => c2 fun bf si hF hS => hNS bf si (hB.trans hF) hS, c3, c4⟩⟩

private abbrev MapInv (C : LoopCtx) (omv? : Option Var) (rm cm : List (Var × BoxExpr)) (bfs : List BufferFoldInfo) : Prop :=
  ∀ b ∈ C.ap.spec.buffers, BufMapInv C omv? rm cm bfs b
private def ReqSafe (C : LoopCtx) (omv? : Option Var) (rq : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ C.ap.spec.buffers, ∀ box, getBoxAssoc rq b.sym = some box → b.sym ∉ C.ap.spec.inputs ∧ b.constant.isNone = true ∧
    (∃ g ∈ C.ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧ box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV C.ap C.r (C.omv omv?)) box ∧ isBoundedBox box = true
private def ReqMono (C : LoopCtx) (rq₁ rq₂ : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ C.ap.spec.buffers, ∀ prevBox, getBoxAssoc rq₁ b.sym = some prevBox →
    ∃ newBox, getBoxAssoc rq₂ b.sym = some newBox ∧ ∀ fnEnv env x, BoxStripSub fnEnv env x prevBox → BoxStripSub fnEnv env x newBox
private def FuncReqCov (C : LoopCtx) (sg : SanitizedFunc) (outBoxes : List BoxExpr) (rq : List (Var × BoxExpr)) : Prop :=
  (∀ sinp ∈ sg.inputs, ∀ inBuf, C.ap.spec.findBuffer? sinp.orig.buffer = some inBuf → inBuf.sym ∉ C.ap.spec.inputs → inBuf.constant.isNone = true →
    let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
    rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧ ∃ rqBox, getBoxAssoc rq inBuf.sym = some rqBox ∧ ∀ fnEnv env, BoxStripSub fnEnv env rawIn rqBox) ∧
  (∀ copyOp o ob padInp padBuf, sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] → sg.inputs[1]? = some padInp →
    C.ap.spec.findBuffer? padInp.orig.buffer = some padBuf → padBuf.sym ∉ C.ap.spec.inputs → padBuf.constant.isNone = true →
    ∃ rqPad, getBoxAssoc rq padBuf.sym = some rqPad ∧ ∀ fnEnv env, BoxStripSub fnEnv env (ob.take padBuf.dims.length) rqPad)
private def OutCovFunc (sg : SanitizedFunc) (outBoxes : List BoxExpr) (b : BufferExpr) (pRaw rawB : BoxExpr) : Prop :=
  (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym → let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
    rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧ ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn pRaw rawB) ∧
  (∀ copyOp oG ob padInp, sg.orig.kind = .copy copyOp true → sg.orig.outputs = [oG] → outBoxes = [ob] → sg.inputs[1]? = some padInp →
    padInp.orig.buffer = b.sym → ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) pRaw rawB)
private def SlideMono (C : LoopCtx) (bfs : List BufferFoldInfo) : Prop :=
  (∀ v bf0 si, findBufFoldList? C.bufFolds0 v = some bf0 → bf0.slideInfo? = some si → ∃ bf1, findBufFoldList? bfs v = some bf1 ∧ bf1.slideInfo? = some si) ∧
  (∀ v bf1 si, findBufFoldList? bfs v = some bf1 → bf1.slideInfo? = some si → (∃ bf0, findBufFoldList? C.bufFolds0 v = some bf0 ∧ bf0.slideInfo? = some si) ∨ si.loopRef = C.r)
private theorem reqMono_trans {C : LoopCtx} {rq₁ rq₂ rq₃ : List (Var × BoxExpr)} (h12 : ReqMono C rq₁ rq₂) (h23 : ReqMono C rq₂ rq₃) : ReqMono C rq₁ rq₃ :=
  fun b hb pb hp => let ⟨m, hm, s1⟩ := h12 b hb pb hp; let ⟨n, hn, s2⟩ := h23 b hb m hm; ⟨n, hn, fun fnEnv env x hx => s2 fnEnv env x (s1 fnEnv env x hx)⟩
private theorem funcReqCov_mono {C : LoopCtx} {sg : SanitizedFunc} {obs : List BoxExpr} {rq₁ rq₂ : List (Var × BoxExpr)}
    (hCov : FuncReqCov C sg obs rq₁) (hM : ReqMono C rq₁ rq₂) : FuncReqCov C sg obs rq₂ :=
  ⟨fun sinp hsinp inBuf hfb hni hnc => let ⟨hl, hb, rq0, hrq0, hS0⟩ := hCov.1 sinp hsinp inBuf hfb hni hnc
    let ⟨rq1, hrq1, hS1⟩ := hM inBuf ((findBuffer?_eq_some_iff C.hv.buf_syms_nodup).mp hfb).1 rq0 hrq0; ⟨hl, hb, rq1, hrq1, fun fnEnv env => hS1 fnEnv env _ (hS0 fnEnv env)⟩,
   fun copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP => let ⟨rq0, hrq0, hS0⟩ := hCov.2 copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP
    let ⟨rq1, hrq1, hS1⟩ := hM padBuf ((findBuffer?_eq_some_iff C.hv.buf_syms_nodup).mp hfbP).1 rq0 hrq0; ⟨rq1, hrq1, fun fnEnv env => hS1 fnEnv env _ (hS0 fnEnv env)⟩⟩

private structure InitCropAt (C : LoopCtx) (base out : List (Var × BoxExpr)) (xs : List (Var × Nat)) : Prop where
  complete : ∀ b ∈ C.ap.spec.buffers, ∃ box, getBoxAssoc out b.sym = some box ∧ box.length = b.dims.length ∧
    BoxSafe (OkVarWithOMV C.ap C.r C.ancOMV) box ∧ (b.sym ∉ C.ap.spec.inputs → isBoundedBox box = true)
  pres : ∀ v, (∀ dim, (v, dim) ∉ xs) → getBoxAssoc out v = getBoxAssoc base v
  tiled : ∀ buf dim, (buf, dim) ∈ xs → ∃ parBox piv, getBoxAssoc base buf = some parBox ∧ parBox[dim]? = some piv ∧
    getBoxAssoc out buf = some (parBox.set dim (IntervalExpr.intersect piv C.tile))

private structure FoldStepInv (C : LoopCtx) (origLB : IntervalExpr) (rawMap0 curMap0 : List (Var × BoxExpr)) (done : List FuncId) (st : LoopFoldState) : Prop where
  shift_nn : 0 ≤ st.curShift
  nxt_ge : C.nextVarId0 ≤ st.nextVarId
  omv_rng : ∀ mv, st.origMinVar? = some mv → C.nextVarId0 ≤ mv.id ∧ mv.id < st.nextVarId
  maps : MapInv C st.origMinVar? st.rawMap st.curMap st.bufFolds
  presRaw : ∀ v, C.untouched done v → getBoxAssoc st.rawMap v = getBoxAssoc rawMap0 v
  presCur : ∀ v, C.untouched done v → getBoxAssoc st.curMap v = getBoxAssoc curMap0 v
  reqSafe : ReqSafe C st.origMinVar? st.reqInL
  reqCov : ∀ fid' ∈ done, ∀ sg, C.ap.findSanFunc? fid' = some sg → ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc st.curMap o.buffer) = some outBoxes → FuncReqCov C sg outBoxes st.reqInL
  outCov : ∀ fid' ∈ done, ∀ sf', C.ap.findSanFunc? fid' = some sf' → ∀ o ∈ sf'.orig.outputs, o.buffer ∉ C.ap.spec.outputs → (∀ dim, (o.buffer, dim) ∉ C.crops) →
    ∀ b pRaw rawB, C.ap.spec.findBuffer? o.buffer = some b → getBoxAssoc C.parRaw o.buffer = some pRaw → getBoxAssoc st.rawMap o.buffer = some rawB →
      ∀ fidG ∈ done, ∀ sg, C.ap.findSanFunc? fidG = some sg → ∀ outBoxes, sg.orig.outputs.mapM (fun o' => getBoxAssoc st.curMap o'.buffer) = some outBoxes → OutCovFunc sg outBoxes b pRaw rawB
  bufFolds : LoopBufFoldsInv C.ap C.sa origLB C.ancOMV C.prevSfiAt C.prevRawAt C.prevOmvsAt st.rawMap st.curMap st.curShift st.origMinVar? (C.finPred done) st.bufFolds
  deferred : ∀ t ∈ st.deferredFolds, C.finPred done t.1 ∧ DeferredFoldValid C.ap C.sa C.ancOMV st.origMinVar? st.rawMap t.1 t.2.1 t.2.2
  slideMono : SlideMono C st.bufFolds

/-! ### Phase 1: `origLoopBounds`, `initCrop`, `st0`, and `unionBoxAssoc` -/

private def LoopBoundsCov (C : LoopCtx) (xs : List (Var × Nat)) (acc : IntervalExpr) : Prop :=
  IntervalSafe (OkVarWithOMV C.ap C.par C.ancOMV) acc ∧ isBoundedInterval acc = true ∧
  ∀ buf dim, (buf, dim) ∈ xs → ∀ pCur piv, getBoxAssoc C.parCur buf = some pCur → pCur[dim]? = some piv →
    ∀ fnEnv env lbLo lbHi, evalPureInterval fnEnv env acc = .ok (some lbLo, some lbHi) →
      ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧ OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)

private theorem certify_origLoopBounds (C : LoopCtx) {origLB : IntervalExpr} {e1 e2 e3 : Var × Nat → BuildError}
    (hFoldLB : C.crops.foldlM (m := Except BuildError) (fun acc? p =>
      match getBoxAssoc C.parCur p.1 with
      | some pb => match pb[p.2]? with
        | some piv => if (!isBoundedInterval piv) = true then .error (e3 p) else .ok (match acc? with | none => some piv | some acc => some (emptyAwareIntervalUnion acc piv))
        | none => .error (e2 p)
      | none => .error (e1 p)) none = .ok (some origLB)) : LoopBoundsCov C C.crops origLB := by
  let PLB (done : List (Var × Nat)) (acc? : Option IntervalExpr) : Prop := (done = [] → acc? = none) ∧ (done ≠ [] → ∃ acc, acc? = some acc ∧ LoopBoundsCov C done acc)
  have hInv : PLB C.crops (some origLB) := by
    refine foldlM_except_inv (P := PLB) C.crops none (some origLB) ⟨fun _ => rfl, fun h => absurd rfl h⟩ ?_ hFoldLB
    intro done p rem acc? acc?' hSplit ⟨hNil, hNe⟩ hStep; rcases p with ⟨buf, dim⟩
    obtain ⟨_, b, _, hfb, _⟩ := (C.hv.loopCrops_valid C.r C.hr1 C.hrLt).2.2 buf dim (by rw [show C.ap.resolved.loopCrops C.r = done ++ (buf, dim) :: rem from hSplit]; simp)
    have hbMem := (findBuffer?_eq_some_iff C.hv.buf_syms_nodup).mp hfb; dsimp only at hStep
    cases hpb : getBoxAssoc C.parCur buf with | none => simp [hpb] at hStep | some pb =>
    cases hpiv : pb[dim]? with | none => simp [hpb, hpiv] at hStep | some piv =>
    cases hPivBnd : isBoundedInterval piv with | false => simp [hpb, hpiv, hPivBnd] at hStep | true =>
    simp only [hpb, hpiv, hPivBnd, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst hStep
    obtain ⟨_, pb', _, hpb', _, _, _, hPbSafe, _⟩ := C.hParComplete b hbMem.1
    rw [hbMem.2, hpb, Option.some.injEq] at hpb'; subst pb'
    have hPivSafe := hPbSafe piv (List.mem_of_getElem? hpiv)
    refine ⟨by simp, fun _ => ?_⟩
    cases hAcc : acc? with
    | none =>
      have hDoneNil : done = [] := by by_contra hne; obtain ⟨_, ha, _⟩ := hNe hne; simp [hAcc] at ha
      subst hDoneNil
      exact ⟨piv, rfl, hPivSafe, hPivBnd, fun buf' dim' hm pCur' piv' hpb2 hpiv2 fnEnv env lbLo lbHi hEv => by
        simp only [List.nil_append, List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl⟩
        rw [hpb, Option.some.injEq] at hpb2; subst hpb2; rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2; exact ⟨lbLo, lbHi, hEv, optIntervalSubset_refl _⟩⟩
    | some acc =>
      obtain ⟨acc0, hAcc0, hAccSafe, hAccBnd, hAccCov⟩ := hNe (fun h => by simp [hNil h] at hAcc)
      rw [hAcc, Option.some.injEq] at hAcc0; subst acc0
      refine ⟨emptyAwareIntervalUnion acc piv, rfl, intervalSafe_emptyAwareIntervalUnion hAccSafe hPivSafe, isBoundedInterval_emptyAwareIntervalUnion hAccBnd hPivBnd,
        fun buf' dim' hm pCur' piv' hpb2 hpiv2 fnEnv env lbLo lbHi hEv => ?_⟩
      obtain ⟨loA, hiA, loB, hiB, hEvA, hEvB, hEqU⟩ := evalPureInterval_emptyAwareIntervalUnion_inv hAccBnd hPivBnd
        (intervalSafe_mono (fun _ _ => trivial) hAccSafe) (intervalSafe_mono (fun _ _ => trivial) hPivSafe) hEv
      have hSub : OptIntervalSubset (some loA, some hiA) (some lbLo, some lbHi) ∧ OptIntervalSubset (some loB, some hiB) (some lbLo, some lbHi) := by
        rw [hEqU]; unfold optIntervalEmptyAwareUnion; by_cases h1 : hiA < loA <;> by_cases h2 : hiB < loB <;> simp [h1, h2]
        all_goals first | exact ⟨.inl ⟨loA, hiA, rfl, rfl, h1⟩, optIntervalSubset_refl _⟩ | exact ⟨optIntervalSubset_refl _, .inl ⟨loB, hiB, rfl, rfl, h2⟩⟩ | exact ⟨.inr ⟨by simp, by simp⟩, .inr ⟨by simp, by simp⟩⟩
      rcases List.mem_append.mp hm with hInD | hEqP
      · obtain ⟨pLo, pHi, hEvP, hSubP⟩ := hAccCov buf' dim' hInD pCur' piv' hpb2 hpiv2 fnEnv env loA hiA hEvA; exact ⟨pLo, pHi, hEvP, optIntervalSubset_trans hSubP hSub.1⟩
      · simp only [List.mem_singleton, Prod.mk.injEq] at hEqP; rcases hEqP with ⟨rfl, rfl⟩
        rw [hpb, Option.some.injEq] at hpb2; subst hpb2; rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2; exact ⟨loB, hiB, hEvB, hSub.2⟩
  obtain ⟨origLB', hEq, hRest⟩ := hInv.2 (C.hv.loopCrops_valid C.r C.hr1 C.hrLt).1; rw [Option.some.injEq] at hEq; subst hEq; exact hRest

private theorem certify_initCrop (C : LoopCtx) {base out : List (Var × BoxExpr)} {e1 e2 : Var × Nat → BuildError}
    (hBaseC : ∀ b ∈ C.ap.spec.buffers, ∃ box, getBoxAssoc base b.sym = some box ∧ box.length = b.dims.length ∧
      BoxSafe (OkVarWithOMV C.ap C.par C.ancOMV) box ∧ (b.sym ∉ C.ap.spec.inputs → isBoundedBox box = true))
    (hIC : C.crops.foldlM (m := Except BuildError) (fun cb x => match getBoxAssoc cb x.1 with
      | some b => match b[x.2]? with | some iv => .ok (setBoxAssoc cb x.1 (b.set x.2 (IntervalExpr.intersect iv C.tile))) | none => .error (e2 x)
      | none => .error (e1 x)) base = .ok out) : InitCropAt C base out C.crops := by
  refine foldlM_except_inv (P := fun done cb => InitCropAt C base cb done) C.crops base out
    ⟨fun b hb => let ⟨box, h1, h2, h3, h4⟩ := hBaseC b hb; ⟨box, h1, h2, C.boxSafe_par_to_r none h3, h4⟩, fun _ _ => rfl, by simp⟩ ?_ hIC
  intro done p rem cbA cbB hSplit ⟨hCompA, hPresA, hDoneA⟩ hStep; rcases p with ⟨buf, dim⟩
  have hBufNotDone : ∀ d', (buf, d') ∉ done := fun d' hm => by
    have hnd := (C.hv.loopCrops_valid C.r C.hr1 C.hrLt).2.1
    rw [show C.ap.resolved.loopCrops C.r = done ++ (buf, dim) :: rem from hSplit, List.map_append, List.map_cons, List.nodup_append] at hnd
    exact hnd.2.2 buf (List.mem_map.mpr ⟨(buf, d'), hm, rfl⟩) buf List.mem_cons_self rfl
  obtain ⟨fP, bP, hProdP, hfbP, _⟩ := (C.hv.loopCrops_valid C.r C.hr1 C.hrLt).2.2 buf dim (by rw [show C.ap.resolved.loopCrops C.r = done ++ (buf, dim) :: rem from hSplit]; simp)
  have hbPMem := (findBuffer?_eq_some_iff C.hv.buf_syms_nodup).mp hfbP
  obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff C.hv.all_out_bufs_nodup).mp hProdP
  have hNotInP := C.not_in_of_out hfP hoP (hbPMem.2.trans hoEq.symm)
  cases hpb : getBoxAssoc cbA buf with | none => simp [hpb] at hStep | some pb =>
  cases hpiv : pb[dim]? with | none => simp [hpb, hpiv] at hStep | some piv =>
  simp only [hpb, hpiv, Except.ok.injEq] at hStep; subst hStep
  obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hCompA bP hbPMem.1; rw [hbPMem.2, hpb, Option.some.injEq] at hpb'; subst pb'
  refine ⟨fun b hb => ?_, fun v hv' => by rw [getBoxAssoc_set_ne _ _ (fun (h : v = buf) => hv' dim (h ▸ List.mem_append_right _ List.mem_cons_self))]; exact hPresA v fun d' hm => hv' d' (List.mem_append_left _ hm),
    fun buf' dim' hm => (List.mem_append.mp hm).elim
      (fun hInD => let ⟨pB, pv, h1, h2, h3⟩ := hDoneA buf' dim' hInD; ⟨pB, pv, h1, h2, by rw [getBoxAssoc_set_ne _ _ (fun (h : buf' = buf) => hBufNotDone dim' (h ▸ hInD)), h3]⟩)
      (fun hEqP => by simp only [List.mem_singleton, Prod.mk.injEq] at hEqP; rcases hEqP with ⟨rfl, rfl⟩; exact ⟨pb, piv, (hPresA buf' hBufNotDone).symm.trans hpb, hpiv, getBoxAssoc_set_self ..⟩)⟩
  by_cases hbe : b.sym = buf
  · obtain rfl := C.buf_eq_of_sym hb hbPMem.1 (hbe.trans hbPMem.2.symm); rw [hbPMem.2]
    exact ⟨_, getBoxAssoc_set_self .., by simp [hPbLen], boxSafe_set hPbSafe (intervalSafe_intersect (hPbSafe piv (List.mem_of_getElem? hpiv)) C.tile_safe),
      fun _ => isBoundedBox_set (hPbBnd hNotInP) (isBoundedInterval_intersect (List.all_eq_true.mp (hPbBnd hNotInP) piv (List.mem_of_getElem? hpiv)) rfl)⟩
  · rw [getBoxAssoc_set_ne _ _ hbe]; exact hCompA b hb

private theorem foldStepInv_init (C : LoopCtx) {origLB : IntervalExpr} {rawMap0 curMap0 : List (Var × BoxExpr)}
    (hR0 : InitCropAt C C.parRaw rawMap0 C.crops) (hC0 : InitCropAt C C.parCur curMap0 C.crops) :
    FoldStepInv C origLB rawMap0 curMap0 [] { rawMap := rawMap0, curMap := curMap0, reqInL := [], bufFolds := C.bufFolds0, curShift := 0, origMinVar? := none, nextVarId := C.nextVarId0, dataParallel := true, deferredFolds := [] } := by
  have hTileS : IntervalSafe (fun _ => True) C.tile := intervalSafe_mono (fun _ _ => trivial) C.tile_safe
  refine {
    shift_nn := le_rfl, nxt_ge := le_rfl, omv_rng := by simp, presRaw := fun _ _ => rfl, presCur := fun _ _ => rfl,
    reqSafe := by simp [ReqSafe, getBoxAssoc], reqCov := by simp, outCov := by simp, deferred := by simp,
    slideMono := ⟨fun _ bf0 si hF hS => ⟨bf0, hF, hS⟩, fun _ bf1 si hF hS => .inl ⟨bf1, hF, hS⟩⟩,
    maps := fun b hb => ⟨
      let ⟨rB, h1, h2, h3, h4⟩ := hR0.complete b hb; let ⟨cB, h5, h6, h7, h8⟩ := hC0.complete b hb; ⟨rB, cB, h1, h5, h2, h6, h3, h7, fun hni => ⟨h4 hni, h8 hni⟩⟩,
      fun pRaw pCur rawB curB hpR hpC hr0 hc0 => by
        obtain ⟨pR', pC', hpR', hpC', hPRL, hPCL, hPRS, hPCS, hPND⟩ := C.hParComplete b hb
        rw [hpR, Option.some.injEq] at hpR'; rw [hpC, Option.some.injEq] at hpC'; subst pR' pC'
        by_cases hT : ∃ d, (b.sym, d) ∈ C.crops
        · obtain ⟨d, hd⟩ := hT; obtain ⟨pR2, pRIv, hpR2, hGetR, hREq⟩ := hR0.tiled b.sym d hd; obtain ⟨pC2, pCIv, hpC2, hGetC, hCEq⟩ := hC0.tiled b.sym d hd
          rw [hpR, Option.some.injEq] at hpR2; rw [hpC, Option.some.injEq] at hpC2; subst pR2 pC2; rw [hr0, Option.some.injEq] at hREq; rw [hc0, Option.some.injEq] at hCEq; subst rawB curB
          have hBoth := fun hni fnEnv env => let ⟨hPRB, hPCB, hParCov⟩ := hPND hni
            have hPRIB := List.all_eq_true.mp hPRB pRIv (List.mem_of_getElem? hGetR); have hPCIB := List.all_eq_true.mp hPCB pCIv (List.mem_of_getElem? hGetC)
            have hPRIS := boxSafe_true_of_okVar hPRS pRIv (List.mem_of_getElem? hGetR); have hPCIS := boxSafe_true_of_okVar hPCS pCIv (List.mem_of_getElem? hGetC)
            And.intro (boxEvalCovers_set_intersect (fnEnv := fnEnv) (env := env) hGetR hPRIB rfl hPRIS hTileS)
              (And.intro (boxEvalCovers_set_intersect (fnEnv := fnEnv) (env := env) hGetC hPCIB rfl hPCIS hTileS)
                (boxEvalCovers_set_intersect_cur (hPRL.trans hPCL.symm) hGetR hGetC (hParCov fnEnv env) hPRIB hPCIB rfl hPRIS hPCIS hTileS))
          exact ⟨fun hni fnEnv env => let ⟨a, c, _, b2⟩ := hBoth hni fnEnv env; ⟨a, b2, c⟩,
            fun hNoSl => by have hPE := C.hParNoSlideEq b hb fun bf si hF hS hAncP => hNoSl bf si hF hS (LoopNest.Ancestor.trans hAncP C.hParAnc)
                            rw [hpC, hpR, Option.some.injEq] at hPE; subst pCur; rw [hGetR, Option.some.injEq] at hGetC; subst pCIv; rfl,
            fun hni _ _ _ _ _ fnEnv env => (hBoth hni fnEnv env).2.2.1, fun _ _ hNT => False.elim (hNT d hd)⟩
        · have hNT : ∀ d, (b.sym, d) ∉ C.crops := fun d hd => hT ⟨d, hd⟩
          rw [hR0.pres b.sym hNT, hpR, Option.some.injEq] at hr0; rw [hC0.pres b.sym hNT, hpC, Option.some.injEq] at hc0; subst rawB curB
          exact ⟨fun hni fnEnv env => ⟨boxEvalCovers_refl fnEnv env pRaw, (hPND hni).2.2 fnEnv env, boxEvalCovers_refl fnEnv env pCur⟩,
            fun hNoSl => Option.some.inj <| hpC.symm.trans <| (C.hParNoSlideEq b hb fun bf si hF hS hAncP => hNoSl bf si hF hS (LoopNest.Ancestor.trans hAncP C.hParAnc)).trans hpR,
            fun hni _ _ _ _ _ fnEnv env eRaw ePC eCur hEvR hEvPC hEvC c => by rw [hEvPC, Except.ok.injEq] at hEvC; subst eCur; exact ⟨fun hc => ⟨(hPND hni).2.2 fnEnv env ePC eRaw hEvPC hEvR c hc, hc⟩, fun h => h.2⟩,
            fun _ _ _ _ => ⟨.inl rfl, .inl rfl⟩⟩⟩,
    bufFolds := ⟨C.hPrevBufs.1, fun b hb => by
      obtain ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSlide⟩ := C.hPrevBufs.2 b hb
      exact ⟨bf, hF, hS, hL, hE, hNP,
        fun d fi hFi => let ⟨h1, h2, hDF, hAncSi⟩ := hFolds d fi hFi; have hLtR : fi.loopRef < C.r := by dsimp [LoopRef, LoopCtx.r] at *; omega
          ⟨h1, Nat.le_of_lt hLtR, fun _ => hDF, fun _ => by dsimp [LoopRef, LoopCtx.r] at *; omega, hAncSi⟩,
        fun si hSi => let ⟨h1, h2, hSV⟩ := hSlide si hSi; have hLtR : si.loopRef < C.r := by dsimp [LoopRef, LoopCtx.r] at *; omega
          ⟨h1, Nat.le_of_lt hLtR, fun _ => hSV, fun _ => by dsimp [LoopRef, LoopCtx.r] at *; omega⟩⟩⟩ }

private theorem unionBoxAssoc_pres (C : LoopCtx) {omv? : Option Var} {rq : List (Var × BoxExpr)} {inBuf : BufferExpr} {addBox : BoxExpr}
    (hInMem : inBuf ∈ C.ap.spec.buffers) (hni : inBuf.sym ∉ C.ap.spec.inputs) (hnc : inBuf.constant.isNone = true)
    (hHasCons : ∃ g ∈ C.ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = inBuf.sym) (hSafeA : ReqSafe C omv? rq)
    (hAddLen : addBox.length = inBuf.dims.length) (hAddSafe : BoxSafe (OkVarWithOMV C.ap C.r (C.omv omv?)) addBox) (hAddBnd : isBoundedBox addBox = true) :
    ReqSafe C omv? (unionBoxAssoc rq inBuf.sym addBox) ∧ ReqMono C rq (unionBoxAssoc rq inBuf.sym addBox) ∧
    ∃ newBox, getBoxAssoc (unionBoxAssoc rq inBuf.sym addBox) inBuf.sym = some newBox ∧ ∀ fnEnv env, BoxStripSub fnEnv env addBox newBox := by
  refine ⟨fun b hb box hbox => ?_, fun b hb prevBox hprev => ?_, ?_⟩
  · by_cases hbs : b.sym = inBuf.sym
    · obtain rfl := C.buf_eq_of_sym hb hInMem hbs; rw [getBoxAssoc_union_self] at hbox
      cases hprev : getBoxAssoc rq b.sym with
      | none => simp only [hprev, Option.some.injEq] at hbox; subst box; exact ⟨hni, hnc, hHasCons, hAddLen, hAddSafe, hAddBnd⟩
      | some prev => simp only [hprev, Option.some.injEq] at hbox; subst box; obtain ⟨_, _, _, hPLen, hPSafe, hPBnd⟩ := hSafeA b hb prev hprev
                     exact ⟨hni, hnc, hHasCons, by rw [boxUnion_length, hPLen, hAddLen, max_self], boxUnion_safe hPSafe hAddSafe, isBoundedBox_boxUnion hPBnd hAddBnd⟩
    · rw [getBoxAssoc_union_ne _ _ hbs] at hbox; exact hSafeA b hb box hbox
  · by_cases hbs : b.sym = inBuf.sym
    · obtain rfl := C.buf_eq_of_sym hb hInMem hbs; obtain ⟨_, _, _, hPLen, hPSafe, hPBnd⟩ := hSafeA b hb prevBox hprev
      exact ⟨boxUnion prevBox addBox, by rw [getBoxAssoc_union_self, hprev], fun _ _ _ hx => boxStripSub_boxUnion_left (hPLen.trans hAddLen.symm) hPBnd hAddBnd (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hx⟩
    · exact ⟨prevBox, by rw [getBoxAssoc_union_ne _ _ hbs]; exact hprev, fun _ _ _ hx => hx⟩
  · rw [getBoxAssoc_union_self]
    cases hprev : getBoxAssoc rq inBuf.sym with
    | none => exact ⟨addBox, rfl, fun _ _ => boxStripSub_refl (boxSafe_true_of_okVar hAddSafe)⟩
    | some prev => obtain ⟨_, _, _, hPLen, hPSafe, hPBnd⟩ := hSafeA inBuf hInMem prev hprev
                   exact ⟨boxUnion prev addBox, rfl, fun _ _ => boxStripSub_boxUnion_right (hPLen.trans hAddLen.symm) hPBnd hAddBnd (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) (boxStripSub_refl (boxSafe_true_of_okVar hAddSafe))⟩

/-! ### Phase 2: Per-Func Step Certification (`slideLoopFunc`) -/

private structure FuncCtx where
  C : LoopCtx
  origLB : IntervalExpr
  rawMap0 : List (Var × BoxExpr)
  curMap0 : List (Var × BoxExpr)
  done : List FuncId
  rem : List FuncId
  fid : FuncId
  sf : SanitizedFunc
  stA : LoopFoldState
  hSplit : C.loopFuncs = done ++ fid :: rem
  hFindSf : C.ap.findSanFunc? fid = some sf
  hPA : FoldStepInv C origLB rawMap0 curMap0 done stA

namespace FuncCtx
private theorem hFidInLF (F : FuncCtx) : F.fid ∈ F.C.loopFuncs := by rw [F.hSplit]; simp
private theorem hFidNotDone (F : FuncCtx) : F.fid ∉ F.done := fun hm => by have hnd := F.C.hLFNodup; rw [F.hSplit, List.nodup_append] at hnd; exact hnd.2.2 F.fid hm F.fid List.mem_cons_self rfl
private theorem hsfMem (F : FuncCtx) : F.sf ∈ F.C.ap.sanFuncs := (F.C.findSanFunc_spec F.hFindSf).1
private theorem hsfId (F : FuncCtx) : F.sf.orig.id = F.fid := (F.C.findSanFunc_spec F.hFindSf).2.1
private theorem hfMem (F : FuncCtx) : F.sf.orig ∈ F.C.ap.spec.funcs := (F.C.findSanFunc_spec F.hFindSf).2.2
private theorem hOutNodup (F : FuncCtx) : (F.sf.orig.outputs.map (·.buffer)).Nodup := by
  obtain ⟨pre, suf, hSp⟩ := List.append_of_mem F.hfMem; have hnd := F.C.hv.all_out_bufs_nodup; rw [hSp, List.flatMap_append, List.flatMap_cons] at hnd; exact (List.nodup_append.mp (List.nodup_append.mp hnd).2.1).1
private theorem out_disj_done (F : FuncCtx) {o : FuncOutput} (ho : o ∈ F.sf.orig.outputs) : ¬ F.C.finPred F.done o.buffer := by
  rintro ⟨fid', hfid', sf', hfsf', o', ho', heq⟩; obtain ⟨_, hsf'Id, hf'Mem⟩ := F.C.findSanFunc_spec hfsf'
  have hf'Eq : sf'.orig = F.sf.orig := Option.some.inj (((findProducer?_some_iff F.C.hv.all_out_bufs_nodup).mpr ⟨hf'Mem, o', ho', heq⟩).symm.trans ((findProducer?_some_iff F.C.hv.all_out_bufs_nodup).mpr ⟨F.hfMem, o, ho, rfl⟩))
  exact F.hFidNotDone ((by rw [← hsf'Id, hf'Eq, F.hsfId] : fid' = F.fid) ▸ hfid')
private theorem input_not_done_or_self (F : FuncCtx) {sinp : SanitizedFuncInput} (hsinp : sinp ∈ F.sf.inputs) : ¬ F.C.finPred (F.done ++ [F.fid]) sinp.orig.buffer := by
  rintro ⟨fid', hfid', sf', hfsf', o', ho', heq⟩; obtain ⟨_, hsf'Id, hf'Mem⟩ := F.C.findSanFunc_spec hfsf'
  obtain ⟨i2, i1, hi2, hi1, hlt⟩ := F.C.hv.order_dep sf'.orig hf'Mem F.sf.orig F.hfMem ⟨sinp.orig, (sanFunc_input_safe F.C.hsfr F.hsfMem hsinp).1, (findProducer?_some_iff F.C.hv.all_out_bufs_nodup).mpr ⟨hf'Mem, o', ho', heq⟩⟩
  rw [F.hsfId] at hi2; rw [hsf'Id] at hi1
  have hFid'InLF : fid' ∈ F.C.loopFuncs := F.hSplit ▸ (List.mem_append.mp hfid').elim (List.mem_append_left _) (fun h1 => by simp at h1; subst h1; exact List.mem_append_right _ List.mem_cons_self)
  have hpa : F.C.ap.spec.loops.isAncestor F.C.r (F.C.ap.resolved.computeAt F.fid) = true := by have := F.hFidInLF; rw [F.C.hLFEq, List.mem_filter] at this; exact this.2
  have hpb : F.C.ap.spec.loops.isAncestor F.C.r (F.C.ap.resolved.computeAt fid') = true := by rw [F.C.hLFEq, List.mem_filter] at hFid'InLF; exact hFid'InLF.2
  obtain ⟨j2, j1, hj2, hj1, hjlt⟩ := idxOf?_filter_lt (p := fun x => F.C.ap.spec.loops.isAncestor F.C.r (F.C.ap.resolved.computeAt x)) F.C.hv.order_nodup hi2 hi1 hlt hpa hpb
  rw [← F.C.hLFEq] at hj2 hj1
  have hj2Eq : j2 = F.done.length := Option.some.inj (hj2.symm.trans (idxOf?_eq_some_of_nodup F.C.hLFNodup (by rw [F.hSplit]; simp)))
  have hj1Le : j1 ≤ F.done.length := (List.mem_append.mp hfid').elim
    (fun hInD => let ⟨k, hk, hgk⟩ := List.getElem_of_mem hInD; have := Option.some.inj (hj1.symm.trans (idxOf?_eq_some_of_nodup F.C.hLFNodup (by rw [F.hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk]))); by omega)
    (fun hEqF => by simp at hEqF; subst hEqF; have := Option.some.inj (hj1.symm.trans hj2); omega)
  omega
end FuncCtx

private structure Step1Inv (F : FuncCtx) (doneO : List FuncOutput) (rm cm : List (Var × BoxExpr)) : Prop where
  maps : MapInv F.C F.stA.origMinVar? rm cm F.stA.bufFolds
  pres : ∀ v, (v ∈ F.C.ap.spec.outputs ∨ (∃ d, (v, d) ∈ F.C.crops) ∨ ∀ o ∈ doneO, o.buffer ≠ v) → getBoxAssoc rm v = getBoxAssoc F.stA.rawMap v ∧ getBoxAssoc cm v = getBoxAssoc F.stA.curMap v
  reqCov : ∀ o ∈ doneO, o.buffer ∉ F.C.ap.spec.outputs → (∀ d, (o.buffer, d) ∉ F.C.crops) →
    ∀ b pRaw rB, F.C.ap.spec.findBuffer? o.buffer = some b → getBoxAssoc F.C.parRaw o.buffer = some pRaw → getBoxAssoc rm o.buffer = some rB →
      ∀ rqB sub, getBoxAssoc F.stA.reqInL o.buffer = some rqB → ∀ fnEnv env, BoxStripSub fnEnv env sub rqB → BoxCoversSubAndPar fnEnv env sub pRaw rB
  unconsOut : ∀ o ∈ doneO, o.buffer ∉ F.C.ap.spec.outputs → (∀ d, (o.buffer, d) ∉ F.C.crops) →
    ∀ b, F.C.ap.spec.findBuffer? o.buffer = some b → (∀ g ∈ F.C.ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
      getBoxAssoc rm o.buffer = some (List.replicate b.dims.length emptyIntervalExpr)

private theorem step1_finalize_outputs (F : FuncCtx) {rawMap1 curMap1 : List (Var × BoxExpr)} {e1 e2 e3 e4 : FuncOutput → BuildError}
    (hStep1 : F.sf.orig.outputs.foldlM (m := Except BuildError) (fun p o =>
      if (decide (o.buffer ∈ F.C.ap.spec.outputs) || F.C.crops.any (fun q => q.1 == o.buffer)) = true then .ok p
      else match F.C.ap.spec.findBuffer? o.buffer with
        | some bExpr => match getBoxAssoc F.C.parRaw o.buffer with
          | some pRaw => match getBoxAssoc F.C.parCur o.buffer with
            | some pCur =>
              let rawBox := match getBoxAssoc F.stA.reqInL o.buffer with
                | some rb => if isSlideFoldCandidate F.C.ap F.C.r F.stA.bufFolds o.buffer then stripAndIntersectReq F.C.ap F.C.r (F.C.omv F.stA.origMinVar?) rb pRaw else boxIntersect rb pRaw
                | none => List.replicate bExpr.dims.length emptyIntervalExpr
              let curBox := match findBufFoldList? F.stA.bufFolds o.buffer with | some bf => if bf.slideInfo?.isSome then boxIntersect rawBox pCur else rawBox | none => rawBox
              if (rawBox.length != bExpr.dims.length || !isBoundedBox rawBox || curBox.length != bExpr.dims.length || !isBoundedBox curBox) = true then .error (e4 o)
              else .ok (setBoxAssoc p.1 o.buffer rawBox, setBoxAssoc p.2 o.buffer curBox)
            | none => .error (e3 o)
          | none => .error (e2 o)
        | none => .error (e1 o))
      (F.stA.rawMap, F.stA.curMap) = .ok (rawMap1, curMap1)) : Step1Inv F F.sf.orig.outputs rawMap1 curMap1 := by
  refine foldlM_except_inv (P := fun doneO p => Step1Inv F doneO p.1 p.2) F.sf.orig.outputs (F.stA.rawMap, F.stA.curMap) (rawMap1, curMap1)
    ⟨F.hPA.maps, fun _ _ => ⟨rfl, rfl⟩, by simp, by simp⟩ ?_ hStep1
  intro doneO o remO ⟨rmA, cmA⟩ ⟨rmB, cmB⟩ hSplitO h1 hStO
  have hoMem : o ∈ F.sf.orig.outputs := by rw [hSplitO]; simp
  have hoNotDone : ∀ o' ∈ doneO, o'.buffer ≠ o.buffer := fun o' ho' heq => by
    have hnd := F.hOutNodup; rw [hSplitO, List.map_append, List.map_cons, List.nodup_append] at hnd
    exact hnd.2.2 o'.buffer (List.mem_map.mpr ⟨o', ho', rfl⟩) o.buffer List.mem_cons_self heq
  dsimp only at hStO
  by_cases hSkip : (decide (o.buffer ∈ F.C.ap.spec.outputs) || F.C.crops.any (fun p => p.1 == o.buffer)) = true
  · simp only [hSkip, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStO; rcases hStO with ⟨rfl, rfl⟩
    have hNotSkip : o.buffer ∉ F.C.ap.spec.outputs → (∀ d, (o.buffer, d) ∉ F.C.crops) → False := fun hno hnt => by
      simp_bool at hSkip; exact hSkip.elim hno fun h => let ⟨d, hd⟩ := (F.C.anyTiled_iff _).mp h; hnt d hd
    exact ⟨h1.maps, fun v hv' => h1.pres v (hv'.imp id (fun h => h.imp id (fun h3 x hx => h3 x (List.mem_append_left _ hx)))),
      fun x hx hno hnt => (List.mem_append.mp hx).elim (h1.reqCov x · hno hnt) (fun hx1 => by simp at hx1; subst hx1; exact False.elim (hNotSkip hno hnt)),
      fun x hx hno hnt => (List.mem_append.mp hx).elim (h1.unconsOut x · hno hnt) (fun hx1 => by simp at hx1; subst hx1; exact False.elim (hNotSkip hno hnt))⟩
  · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hStO
    have hoNotOut : o.buffer ∉ F.C.ap.spec.outputs := fun hm => by simp [hm] at hSkip
    have hoNotTiled : ∀ d, (o.buffer, d) ∉ F.C.crops := fun d hd => by have := (F.C.anyTiled_iff _).mpr ⟨d, hd⟩; simp [this] at hSkip
    cases hfb : F.C.ap.spec.findBuffer? o.buffer with | none => simp [hfb] at hStO | some bExpr =>
    cases hpR : getBoxAssoc F.C.parRaw o.buffer with | none => simp [hfb, hpR] at hStO | some pRaw =>
    cases hpC : getBoxAssoc F.C.parCur o.buffer with | none => simp [hfb, hpR, hpC] at hStO | some pCur =>
    simp only [hfb, hpR, hpC] at hStO
    have hbMem := (findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mp hfb
    obtain ⟨pR', pC', hpR', hpC', hPRL, hPCL, hPRS, hPCS, hPND⟩ := F.C.hParComplete bExpr hbMem.1
    rw [hbMem.2, hpR, Option.some.injEq] at hpR'; rw [hbMem.2, hpC, Option.some.injEq] at hpC'; subst pR' pC'
    obtain ⟨hPRB, hPCB, _⟩ := hPND (F.C.not_in_of_out F.hfMem hoMem hbMem.2)
    have hPRSR := F.C.boxSafe_par_to_r F.stA.origMinVar? hPRS; have hPCSR := F.C.boxSafe_par_to_r F.stA.origMinVar? hPCS
    set rawBox := match getBoxAssoc F.stA.reqInL o.buffer with
      | some rb => if isSlideFoldCandidate F.C.ap F.C.r F.stA.bufFolds o.buffer then stripAndIntersectReq F.C.ap F.C.r (F.C.omv F.stA.origMinVar?) rb pRaw else boxIntersect rb pRaw
      | none => List.replicate bExpr.dims.length emptyIntervalExpr
    set curBox := match findBufFoldList? F.stA.bufFolds o.buffer with | some bf => if bf.slideInfo?.isSome then boxIntersect rawBox pCur else rawBox | none => rawBox
    split at hStO; · cases hStO
    rename_i hBad; simp only [Except.ok.injEq, Prod.mk.injEq] at hStO; rcases hStO with ⟨rfl, rfl⟩
    simp only [Bool.or_eq_true, bne_iff_ne, Bool.not_eq_true', not_or] at hBad
    have hRawLen : rawBox.length = bExpr.dims.length := by have := hBad.1.1.1; omega
    have hRawBnd : isBoundedBox rawBox = true := by cases h0 : isBoundedBox rawBox with | true => rfl | false => exact absurd h0 hBad.1.1.2
    have hCurLen : curBox.length = bExpr.dims.length := by have := hBad.1.2; omega
    have hCurBnd : isBoundedBox curBox = true := by cases h0 : isBoundedBox curBox with | true => rfl | false => exact absurd h0 hBad.2
    have hRawProps : BoxSafe (OkVarWithOMV F.C.ap F.C.r (F.C.omv F.stA.origMinVar?)) rawBox ∧ (∀ fnEnv env, BoxEvalCovers fnEnv env rawBox pRaw) ∧
        (∀ rqB sub, getBoxAssoc F.stA.reqInL o.buffer = some rqB → ∀ fnEnv env, BoxStripSub fnEnv env sub rqB → BoxCoversSubAndPar fnEnv env sub pRaw rawBox) := by
      dsimp only [rawBox]
      cases hrq : getBoxAssoc F.stA.reqInL o.buffer with
      | none => exact ⟨boxSafe_replicate_empty _, fun _ _ => hPRL ▸ boxEvalCovers_emptyReplicate, fun _ _ h => by simp at h⟩
      | some rb =>
        obtain ⟨_, _, _, hRbLen, hRbSafe, hRbBnd⟩ := F.hPA.reqSafe bExpr hbMem.1 rb (hbMem.2 ▸ hrq)
        have hL := hRbLen.trans hPRL.symm; have hRS := boxSafe_true_of_okVar hRbSafe; have hPS := boxSafe_true_of_okVar hPRSR
        by_cases hCnd : isSlideFoldCandidate F.C.ap F.C.r F.stA.bufFolds o.buffer = true
        · simp only [hCnd, ↓reduceIte]
          exact ⟨stripAndIntersectReq_safe hRbSafe hPRSR, stripAndIntersectReq_covers_par hL hRbBnd hPRB hRS hPS,
            fun _ sub hrqB _ _ hSub => by rw [Option.some.injEq] at hrqB; subst hrqB; exact stripAndIntersectReq_covers_sub_and_par hL hRbBnd hPRB hRS hPS hSub⟩
        · simp only [hCnd, Bool.false_eq_true, ↓reduceIte]
          exact ⟨boxIntersect_safe hRbSafe hPRSR, fun _ _ => boxEvalCovers_boxIntersect_right hL hRbBnd hPRB hRS hPS,
            fun _ sub hrqB _ _ hSub => by rw [Option.some.injEq] at hrqB; subst hrqB; exact boxIntersect_covers_sub_and_par hL hRbBnd hPRB hRS hPS hSub⟩
    obtain ⟨hRawSafe, hRawCovPar, hRawCovReq⟩ := hRawProps
    obtain ⟨bfA, hBfAFind, _, _, _, _, _, hBfASlide⟩ := F.hPA.bufFolds.2 bExpr hbMem.1
    have hCurProps : BoxSafe (OkVarWithOMV F.C.ap F.C.r (F.C.omv F.stA.origMinVar?)) curBox ∧ (∀ fnEnv env, BoxEvalCovers fnEnv env curBox rawBox ∧ BoxEvalCovers fnEnv env curBox pCur) ∧
        ((∀ bf si, findBufFoldList? F.stA.bufFolds bExpr.sym = some bf → bf.slideInfo? = some si → ¬ F.C.ap.spec.loops.Ancestor si.loopRef F.C.r) → curBox = rawBox) ∧
        (∀ bf si, findBufFoldList? F.C.bufFolds0 bExpr.sym = some bf → bf.slideInfo? = some si → F.C.ap.spec.loops.Ancestor si.loopRef F.C.r →
          ∀ fnEnv env eRaw eParCur eCur, evalPureBox fnEnv env rawBox = .ok eRaw → evalPureBox fnEnv env pCur = .ok eParCur → evalPureBox fnEnv env curBox = .ok eCur →
            ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔ MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c) := by
      dsimp only [curBox]; rw [← hbMem.2, hBfAFind]
      cases hSl : bfA.slideInfo? with
      | none =>
        simp only [hSl, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
        have hNoOld : ∀ bf0 si0, findBufFoldList? F.C.bufFolds0 bExpr.sym = some bf0 → bf0.slideInfo? = some si0 → False := fun bf0 si0 hF0 hS0 => by
          obtain ⟨bf1, hF1, hS1⟩ := F.hPA.slideMono.1 bExpr.sym bf0 si0 hF0 hS0; rw [hBfAFind, Option.some.injEq] at hF1; subst bf1; simp [hSl] at hS1
        have hParEq : pCur = pRaw := Option.some.inj <| (hbMem.2 ▸ hpC).symm.trans <| (F.C.hParNoSlideEq bExpr hbMem.1 fun bf0 si0 hF0 hS0 _ => hNoOld bf0 si0 hF0 hS0).trans (hbMem.2 ▸ hpR)
        exact ⟨hRawSafe, fun fnEnv env => ⟨boxEvalCovers_refl fnEnv env rawBox, hParEq ▸ hRawCovPar fnEnv env⟩, fun _ => trivial, fun bf0 si0 hF0 hS0 _ => False.elim (hNoOld bf0 si0 hF0 hS0)⟩
      | some si =>
        simp only [hSl, Option.isSome_some, ↓reduceIte]
        have hLC := hRawLen.trans hPCL.symm; have hRS := boxSafe_true_of_okVar hRawSafe; have hPS := boxSafe_true_of_okVar hPCSR
        refine ⟨boxIntersect_safe hRawSafe hPCSR, fun _ _ => ⟨boxEvalCovers_boxIntersect_left hLC hRawBnd hPCB hRS hPS, boxEvalCovers_boxIntersect_right hLC hRawBnd hPCB hRS hPS⟩,
          fun hNoSl => False.elim ?_, fun _ _ _ _ _ fnEnv env eR ePC eC hER hEPC hEC c => by
            obtain ⟨eR', ePC', hR', hPC', hIff⟩ := evalPureBox_boxIntersect_inv hLC hRawBnd hPCB hRS hPS hEC
            rw [hER, Except.ok.injEq] at hR'; rw [hEPC, Except.ok.injEq] at hPC'; subst eR' ePC'; exact hIff c⟩
        obtain ⟨_, hSiLe, hSiLt, _⟩ := hBfASlide si hSl
        have hProdB : F.C.ap.spec.findProducer? bExpr.sym = some F.sf.orig := (findProducer?_some_iff F.C.hv.all_out_bufs_nodup).mpr ⟨F.hfMem, o, hoMem, hbMem.2.symm⟩
        have hAncRP : F.C.ap.spec.loops.Ancestor F.C.r (F.C.ap.resolved.computeAt F.sf.orig.id) := by
          have := F.hFidInLF; rw [F.C.hLFEq, List.mem_filter] at this
          exact (LoopNest.isAncestor_iff_Ancestor F.C.hv.tree_wf (F.C.hv.func_scopes_valid F.sf.orig F.hfMem).2.1).mp (F.hsfId ▸ this.2)
        have hAncSiP := if hlt : si.loopRef < F.C.r then ((hSiLt hlt).2.2.2.1 F.sf.orig hProdB).1 else (show si.loopRef = F.C.r by dsimp [LoopRef, LoopCtx.r] at *; omega) ▸ hAncRP
        exact hNoSl bfA si rfl hSl (LoopNest.Ancestor_of_common_desc F.C.hv.tree_wf (F.C.hv.func_scopes_valid F.sf.orig F.hfMem).2.1 hAncSiP hAncRP hSiLe)
    obtain ⟨hCurSafe, hCurCov, hCurNoSl, hCurDescSl⟩ := hCurProps
    have hRqNoneOfUnc : (∀ g ∈ F.C.ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ bExpr.sym) → getBoxAssoc F.stA.reqInL o.buffer = none := fun hUnc => by
      cases hq : getBoxAssoc F.stA.reqInL o.buffer with | none => rfl | some box => obtain ⟨_, _, ⟨g, hg, inp, hinp, hEqB⟩, _⟩ := F.hPA.reqSafe bExpr hbMem.1 box (hbMem.2 ▸ hq); exact absurd hEqB (hUnc g hg inp hinp)
    refine {
      maps := fun b hb => by
        by_cases hEq : b.sym = o.buffer
        · obtain rfl := F.C.buf_eq_of_sym hb hbMem.1 (hEq.trans hbMem.2.symm)
          refine ⟨⟨rawBox, curBox, hbMem.2 ▸ getBoxAssoc_set_self .., hbMem.2 ▸ getBoxAssoc_set_self .., hRawLen, hCurLen, hRawSafe, hCurSafe, fun _ => ⟨hRawBnd, hCurBnd⟩⟩,
            fun pR1 pC1 rB cB hp1 hp2 hr1 hc1 => ?_⟩
          rw [hbMem.2, hpR, Option.some.injEq] at hp1; rw [hbMem.2, hpC, Option.some.injEq] at hp2; rw [hbMem.2, getBoxAssoc_set_self, Option.some.injEq] at hr1 hc1; subst pR1 pC1 rB cB
          refine ⟨fun _ fnEnv env => ⟨hRawCovPar fnEnv env, (hCurCov fnEnv env).1, (hCurCov fnEnv env).2⟩, hCurNoSl, fun _ => hCurDescSl, fun _ _ _ hUnc => ?_⟩
          have hRqN := hRqNoneOfUnc hUnc; refine ⟨.inr (by dsimp only [rawBox]; rw [hRqN]), ?_⟩
          dsimp only [curBox, rawBox]; simp only [hRqN]; cases findBufFoldList? F.stA.bufFolds o.buffer with | none => exact .inr (.inl rfl) | some bf => cases hS : bf.slideInfo? <;> simp [hS]
        · exact (h1.maps b hb).of_agree (fun _ h => h) (getBoxAssoc_set_ne _ _ hEq) (getBoxAssoc_set_ne _ _ hEq) rfl
      pres := fun v hv' => by
        have hne : v ≠ o.buffer := hv'.elim (fun h heq => hoNotOut (heq ▸ h)) (fun h => h.elim (fun ⟨d, hd⟩ heq => hoNotTiled d (heq ▸ hd)) (fun h3 => Ne.symm (h3 o (List.mem_append_right _ List.mem_cons_self))))
        rw [getBoxAssoc_set_ne _ _ hne, getBoxAssoc_set_ne _ _ hne]; exact h1.pres v (hv'.imp id (fun h => h.imp id (fun h3 x hx => h3 x (List.mem_append_left _ hx))))
      reqCov := fun x hx hno hnt b pR1 rB hfb1 hp1 hr1' rqB sub hrq fnEnv env hSub => (List.mem_append.mp hx).elim
        (fun hxd => h1.reqCov x hxd hno hnt b pR1 rB hfb1 hp1 (by rw [getBoxAssoc_set_ne _ _ (hoNotDone x hxd)] at hr1'; exact hr1') rqB sub hrq fnEnv env hSub)
        (fun hx1 => by simp at hx1; subst hx1; rw [hpR, Option.some.injEq] at hp1; rw [getBoxAssoc_set_self, Option.some.injEq] at hr1'; subst pR1 rB; exact hRawCovReq rqB sub hrq fnEnv env hSub)
      unconsOut := fun x hx hno hnt b hfb1 hUnc => (List.mem_append.mp hx).elim
        (fun hxd => by rw [getBoxAssoc_set_ne _ _ (hoNotDone x hxd)]; exact h1.unconsOut x hxd hno hnt b hfb1 hUnc)
        (fun hx1 => by simp at hx1; subst hx1; rw [hfb, Option.some.injEq] at hfb1; subst b; rw [getBoxAssoc_set_self]; dsimp only [rawBox]; rw [hRqNoneOfUnc hUnc]) }

private structure Step2Inv (F : FuncCtx) (rawMap1 curMap1 : List (Var × BoxExpr)) (doneO : List FuncOutput) (stD : LoopFoldState) : Prop where
  raw_eq : stD.rawMap = rawMap1
  req_eq : stD.reqInL = F.stA.reqInL
  sh_ge : F.stA.curShift ≤ stD.curShift
  nxt_ge : F.stA.nextVarId ≤ stD.nextVarId
  omv_mono : ∀ mv, F.stA.origMinVar? = some mv → stD.origMinVar? = some mv
  omv_rng : ∀ mv, stD.origMinVar? = some mv → F.C.nextVarId0 ≤ mv.id ∧ mv.id < stD.nextVarId
  maps : MapInv F.C stD.origMinVar? stD.rawMap stD.curMap stD.bufFolds
  presOut : ∀ v, (∀ o ∈ doneO, o.buffer ≠ v) → getBoxAssoc stD.curMap v = getBoxAssoc curMap1 v ∧ findBufFoldList? stD.bufFolds v = findBufFoldList? F.stA.bufFolds v
  pres0 : ∀ v, F.C.untouched (F.done ++ [F.fid]) v → getBoxAssoc stD.curMap v = getBoxAssoc F.curMap0 v
  bufFolds : LoopBufFoldsInv F.C.ap F.C.sa F.origLB F.C.ancOMV F.C.prevSfiAt F.C.prevRawAt F.C.prevOmvsAt stD.rawMap stD.curMap stD.curShift stD.origMinVar? (F.C.finPred (F.done ++ [F.fid])) stD.bufFolds
  deferred : ∀ t ∈ stD.deferredFolds, F.C.finPred (F.done ++ [F.fid]) t.1 ∧ DeferredFoldValid F.C.ap F.C.sa F.C.ancOMV stD.origMinVar? stD.rawMap t.1 t.2.1 t.2.2
  slideMono : SlideMono F.C stD.bufFolds

private theorem step2_slide_outputs (F : FuncCtx) {rawMap1 curMap1 : List (Var × BoxExpr)} (h1 : Step1Inv F F.sf.orig.outputs rawMap1 curMap1) :
    let stepTotalOk := isTotalArithExpr F.C.sa.step && exprAlwaysInt F.C.ap 0 [] F.C.sa.step
    let st1Mid : LoopFoldState := { F.stA with rawMap := rawMap1, curMap := curMap1 }
    Step2Inv F rawMap1 curMap1 F.sf.orig.outputs (F.sf.orig.outputs.foldl (slideFuncOutputStep F.C.ap F.C.sa F.origLB.min F.C.crops F.C.ancOMV F.sf.orig stepTotalOk) st1Mid) := by
  intro stepTotalOk st1Mid
  have hAgreeDone : ∀ v, F.C.finPred F.done v → getBoxAssoc rawMap1 v = getBoxAssoc F.stA.rawMap v ∧ getBoxAssoc curMap1 v = getBoxAssoc F.stA.curMap v :=
    fun v hvFin => h1.pres v (.inr (.inr fun o ho heq => F.out_disj_done ho (heq ▸ hvFin)))
  have hInit : Step2Inv F rawMap1 curMap1 [] st1Mid := {
    raw_eq := rfl, req_eq := rfl, sh_ge := le_rfl, nxt_ge := le_rfl, omv_mono := fun _ h => h, omv_rng := F.hPA.omv_rng, maps := h1.maps, presOut := fun _ _ => ⟨rfl, rfl⟩,
    pres0 := fun v hv' => by
      rw [(h1.pres v (hv'.imp id (fun h => h.imp id (fun h3 o ho heq => h3 ⟨F.fid, List.mem_append_right _ List.mem_cons_self, F.sf, F.hFindSf, o, ho, heq⟩)))).2]
      exact F.hPA.presCur v (hv'.imp id (fun h => h.imp id (fun h3 hF => h3 (F.C.finPred_mono hF))))
    bufFolds := loopBufFoldsInv_mono F.C.ha F.C.hrLt F.hPA.bufFolds le_rfl (fun _ h => h) (fun _ => F.C.finPred_mono) (fun v hv => (hAgreeDone v hv).1) (fun v hv => (hAgreeDone v hv).2)
    deferred := fun t ht => let ⟨hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT, hGRT, hRest⟩ := F.hPA.deferred t ht
      ⟨F.C.finPred_mono hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT, by dsimp only [st1Mid]; rw [(hAgreeDone t.1 hFT).1, hGRT], hRest⟩
    slideMono := F.hPA.slideMono }
  refine list_foldl_pref_inv (Step2Inv F rawMap1 curMap1) _ F.sf.orig.outputs st1Mid hInit fun doneO o remO stD hSplitO hD => ?_
  have hoMem : o ∈ F.sf.orig.outputs := by rw [hSplitO]; simp
  show Step2Inv F rawMap1 curMap1 (doneO ++ [o]) (slideFuncOutputStep F.C.ap F.C.sa F.origLB.min F.C.crops F.C.ancOMV F.sf.orig stepTotalOk stD o)
  unfold slideFuncOutputStep; dsimp only
  by_cases hCand : isSlideFoldCandidate F.C.ap F.C.r stD.bufFolds o.buffer = true
  swap; · simp only [hCand, Bool.not_false, ↓reduceIte]; exact { hD with presOut := fun v hv' => hD.presOut v fun x hx => hv' x (List.mem_append_left _ hx) }
  simp only [hCand, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  obtain ⟨nodeO, bfO, hNodeO, hBfO, _, hNotOutO, _, _, hNoSlideO, _⟩ := isSlideFoldCandidate_imp F.C.ha F.C.hr1 F.C.hrLt hCand
  obtain ⟨bO, hbOMem, hfbO⟩ : ∃ bO, (bO ∈ F.C.ap.spec.buffers ∧ bO.sym = o.buffer) ∧ F.C.ap.spec.findBuffer? o.buffer = some bO := by
    have hM : o.buffer ∈ F.C.ap.spec.buffers.map (·.sym) := F.C.ha.nodes_map ▸ List.mem_map.mpr ⟨nodeO, List.mem_of_find?_eq_some hNodeO, beq_iff_eq.mp (List.find?_some (p := fun x : BufferNode => x.sym == o.buffer) hNodeO)⟩
    obtain ⟨bO, hbO, hbOS⟩ := List.mem_map.mp hM; exact ⟨bO, ⟨hbO, hbOS⟩, (findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mpr ⟨hbO, hbOS⟩⟩
  have hProdO : F.C.ap.spec.findProducer? bO.sym = some F.sf.orig := (findProducer?_some_iff F.C.hv.all_out_bufs_nodup).mpr ⟨F.hfMem, o, hoMem, hbOMem.2.symm⟩
  have hNotInBO := F.C.not_in_of_out F.hfMem hoMem hbOMem.2
  obtain ⟨rawB, curB0, hGetR, hGetC, hRLen, _, hRSafe, _, hRBnd⟩ := (hD.maps bO hbOMem.1).complete
  obtain ⟨pR0, pC0, hpR0, hpC0, _⟩ := F.C.hParComplete bO hbOMem.1
  have hCurEqRaw : curB0 = rawB := ((hD.maps bO hbOMem.1).rel pR0 pC0 rawB curB0 hpR0 hpC0 hGetR hGetC).2.1 fun bf' si' hF' hS' _ => by rw [hbOMem.2, hBfO, Option.some.injEq] at hF'; subst bf'; simp [hNoSlideO] at hS'
  subst curB0; rw [← hbOMem.2, hGetR, hGetC]; dsimp only
  have hFinBO : F.C.finPred (F.done ++ [F.fid]) bO.sym := ⟨F.fid, List.mem_append_right _ List.mem_cons_self, F.sf, F.hFindSf, o, hoMem, hbOMem.2.symm⟩
  have hDims := slideOutputDims_props F.C.ha F.C.hr1 F.C.hrLt F.C.hFindSa F.C.hLvEq F.hsfMem (F.hsfId.symm ▸ F.hFidInLF)
    hbOMem.1 hProdO hGetR hGetC hRLen (hRBnd hNotInBO).1 hRSafe (hbOMem.2.symm ▸ hCand) (le_trans F.hPA.nxt_ge hD.nxt_ge) hD.omv_rng hFinBO
    hD.bufFolds hD.deferred (fun bf hF => by rw [hbOMem.2, hBfO, Option.some.injEq] at hF; subst bf; exact hNoSlideO)
  set resD := rawB.zipIdx.foldl (slideDimStep F.C.ap F.C.sa F.origLB.min F.C.ancOMV F.sf.orig bO.sym rawB (allConsumersInLoop F.C.ap F.C.r bO.sym) (F.C.crops.any (fun p => p.1 == bO.sym)) stepTotalOk) (stD, rawB)
  dsimp only at hDims
  obtain ⟨hFRaw, hFCur, hFReq, hFSh, hFNxt, hFOmvM, hFOmvR, hFLen, hFBnd, hFSafe, hFCov, hFNoSl, hFSlR, hFOthBf, hFBuf, hFDef⟩ := hDims
  have hNoSlOld : ∀ bf0 si0, findBufFoldList? F.C.bufFolds0 bO.sym = some bf0 → bf0.slideInfo? = some si0 → False := fun bf0 si0 hF0 hS0 => by
    obtain ⟨bf1, hF1, hS1⟩ := hD.slideMono.1 bO.sym bf0 si0 hF0 hS0; rw [hbOMem.2, hBfO, Option.some.injEq] at hF1; subst bf1; simp [hNoSlideO] at hS1
  have hTiledEq : (∃ d, (bO.sym, d) ∈ F.C.crops) → resD.2 = rawB := fun ⟨d, hd⟩ => by
    obtain ⟨bfF, hFF, _, _, _, _, _, hSlF⟩ := hFBuf.2 bO hbOMem.1
    cases hS : bfF.slideInfo? with | none => exact hFNoSl bfF hFF hS | some si => exact False.elim (((hSlF si hS).2.2.2 (hFSlR bfF si hFF hS)).2.2.2.2.1 d hd)
  refine {
    raw_eq := hFRaw.trans hD.raw_eq, req_eq := hFReq.trans hD.req_eq, sh_ge := le_trans hD.sh_ge hFSh, nxt_ge := le_trans hD.nxt_ge hFNxt,
    omv_mono := fun mv hm => hFOmvM mv (hD.omv_mono mv hm), omv_rng := hFOmvR, bufFolds := hFBuf, deferred := hFDef,
    maps := fun b hb => by
      by_cases hEq : b.sym = bO.sym
      · obtain rfl := F.C.buf_eq_of_sym hb hbOMem.1 hEq
        refine ⟨⟨rawB, resD.2, hFRaw ▸ hGetR, getBoxAssoc_set_self .., hRLen, hFLen, F.C.boxSafe_omv_mono hFOmvM hRSafe, hFSafe, fun _ => ⟨(hRBnd hNotInBO).1, hFBnd⟩⟩,
          fun pR1 pC1 rB cB hp1 hp2 hr1 hc1 => ?_⟩
        rw [hFRaw, hGetR, Option.some.injEq] at hr1; rw [getBoxAssoc_set_self, Option.some.injEq] at hc1; subst rB cB
        refine ⟨fun hni fnEnv env => let hCov0 := ((hD.maps b hb).rel pR1 pC1 rawB rawB hp1 hp2 hGetR hGetC).1 hni fnEnv env
            ⟨hCov0.1, (hFCov fnEnv env).1, boxEvalCovers_trans (hFCov fnEnv env).1 hCov0.2.2 (hFCov fnEnv env).2⟩,
          fun hNoSl => let ⟨bfF, hFF, _⟩ := hFBuf.2 b hb; hFNoSl bfF hFF (by cases hS : bfF.slideInfo? with | none => rfl | some si => exact False.elim (hNoSl bfF si hFF hS ((hFSlR bfF si hFF hS) ▸ LoopNest.Ancestor.refl _))),
          fun _ bf0 si0 hF0 hS0 => False.elim (hNoSlOld bf0 si0 hF0 hS0),
          fun hno _ hnt hUnc => by
            have hRawE : rawB = List.replicate b.dims.length emptyIntervalExpr := by have h1u := h1.unconsOut o hoMem (hbOMem.2 ▸ hno) (fun d => hbOMem.2 ▸ hnt d) b hfbO hUnc; rw [hD.raw_eq, hbOMem.2, h1u, Option.some.injEq] at hGetR; exact hGetR.symm
            have hResEq : resD = (stD, rawB) := by dsimp only [resD]; rw [hRawE]; exact slideOutputDims_emptyReplicate ..
            exact ⟨.inr hRawE, .inr (.inl (by rw [hResEq]; exact hRawE))⟩⟩
      · exact (hD.maps b hb).of_agree hFOmvM (congrArg (fun m => getBoxAssoc m b.sym) hFRaw) (by rw [getBoxAssoc_set_ne _ _ hEq, hFCur]) (hFOthBf b.sym hEq)
    presOut := fun v hv' => by have hne : v ≠ bO.sym := hbOMem.2 ▸ Ne.symm (hv' o (List.mem_append_right _ List.mem_cons_self)); rw [getBoxAssoc_set_ne _ _ hne, hFCur, hFOthBf v hne]; exact hD.presOut v fun x hx => hv' x (List.mem_append_left _ hx)
    pres0 := fun v hv' => by
      by_cases hEq : v = bO.sym
      · subst hEq; rcases hv' with hOut | hTld | hNF
        · have hOutEq := (F.C.ha.nodeValid hbOMem.1 (hbOMem.2 ▸ hNodeO)).isOutput_eq; rw [hNotOutO] at hOutEq; exact absurd hOut (by simpa using hOutEq.symm)
        · rw [getBoxAssoc_set_self, hTiledEq hTld, ← hGetC]; exact hD.pres0 bO.sym (.inr (.inl hTld))
        · exact absurd hFinBO hNF
      · rw [getBoxAssoc_set_ne _ _ hEq, hFCur]; exact hD.pres0 v hv'
    slideMono := ⟨fun v bf0 si hF0 hS0 => if hEq : v = bO.sym then False.elim (hNoSlOld bf0 si (hEq ▸ hF0) hS0) else let ⟨bf1, hF1, hS1⟩ := hD.slideMono.1 v bf0 si hF0 hS0; ⟨bf1, (hFOthBf v hEq).trans hF1, hS1⟩,
      fun v bf1 si hF1 hS1 => if hEq : v = bO.sym then by subst hEq; exact .inr (hFSlR bf1 si hF1 hS1) else hD.slideMono.2 v bf1 si ((hFOthBf v hEq).symm.trans hF1) hS1⟩ }

private theorem step3_propagate_reqs (F : FuncCtx) {rawMap1 curMap1 : List (Var × BoxExpr)} {st2 stB : LoopFoldState} {outBoxes : List BoxExpr} {rq1 : List (Var × BoxExpr)}
    {eOut : FuncOutput → BuildError} {eIn1 ePad1 : SanitizedFuncInput → BuildError} {eIn2 ePad2 : BufferExpr → BuildError}
    (h2 : Step2Inv F rawMap1 curMap1 F.sf.orig.outputs st2)
    (hOutB : F.sf.orig.outputs.mapM (m := Except BuildError) (fun o => match getBoxAssoc st2.curMap o.buffer with | some ob => .ok ob | none => .error (eOut o)) = .ok outBoxes)
    (hRq1 : F.sf.inputs.foldlM (m := Except BuildError) (fun rq sinp => match F.C.ap.spec.findBuffer? sinp.orig.buffer with
      | some inBuf => if (!(inBuf.sym ∈ F.C.ap.spec.inputs) && inBuf.constant.isNone) = true then
          let rawIn := computeInputBounds F.sf.toFunc sinp.toFuncInput outBoxes
          if (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true then .error (eIn2 inBuf) else .ok (unionBoxAssoc rq inBuf.sym rawIn)
        else .ok rq
      | none => .error (eIn1 sinp)) st2.reqInL = .ok rq1)
    (hPad : (match F.sf.orig.kind, F.sf.inputs, outBoxes with
      | .copy _ true, [_, padInp], [ob] => match F.C.ap.spec.findBuffer? padInp.orig.buffer with
        | some padBuf => if (!(padBuf.sym ∈ F.C.ap.spec.inputs) && padBuf.constant.isNone) = true then
            let padDemand := ob.take padBuf.dims.length
            if (padDemand.length != padBuf.dims.length || !isBoundedBox padDemand) = true then Except.error (ePad2 padBuf) else Except.ok { st2 with reqInL := unionBoxAssoc rq1 padBuf.sym padDemand }
          else Except.ok { st2 with reqInL := rq1 }
        | none => Except.error (ePad1 padInp)
      | _, _, _ => Except.ok { st2 with reqInL := rq1 }) = Except.ok stB) :
    ∃ rq2, stB = { st2 with reqInL := rq2 } ∧ F.sf.orig.outputs.mapM (fun o => getBoxAssoc st2.curMap o.buffer) = some outBoxes ∧
      ReqSafe F.C st2.origMinVar? rq2 ∧ ReqMono F.C st2.reqInL rq2 ∧ FuncReqCov F.C F.sf outBoxes rq2 := by
  obtain ⟨hOBLen, hOBGet⟩ := list_mapM_except_ok_iff.mp hOutB
  have hOBAt : ∀ (i : Nat) (o : FuncOutput) (ob : BoxExpr), F.sf.orig.outputs[i]? = some o → outBoxes[i]? = some ob → getBoxAssoc st2.curMap o.buffer = some ob :=
    fun i o ob ho hob => by have h := hOBGet i o ob ho hob; cases hg : getBoxAssoc st2.curMap o.buffer <;> simp_all
  have hOutMap : F.sf.orig.outputs.mapM (fun o => getBoxAssoc st2.curMap o.buffer) = some outBoxes := list_mapM_option_eq_some_iff.mpr ⟨hOBLen, hOBAt⟩
  have hOutSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarWithOMV F.C.ap F.C.r (F.C.omv st2.origMinVar?)) ob := fun ob hob => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hob; have ho : F.sf.orig.outputs[i]? = some (F.sf.orig.outputs[i]'(by omega)) := List.getElem?_eq_getElem (by omega)
    obtain ⟨b0, hfb0, _⟩ := F.C.hv.funcs_outputs_valid F.sf.orig F.hfMem _ (List.mem_of_getElem? ho)
    have hb0 := (findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mp hfb0; obtain ⟨_, ob', _, hob', _, _, _, hS, _⟩ := (h2.maps b0 hb0.1).complete
    rw [hb0.2, hOBAt i _ _ ho (List.getElem?_eq_getElem hi), Option.some.injEq] at hob'; exact hob' ▸ hS
  have hRqSafeInit : ReqSafe F.C st2.origMinVar? st2.reqInL := fun b hb box hbox =>
    let ⟨h1, h2', h3, h4, h5, h6⟩ := F.hPA.reqSafe b hb box (h2.req_eq ▸ hbox); ⟨h1, h2', h3, h4, F.C.boxSafe_omv_mono h2.omv_mono h5, h6⟩
  let PInL (doneI : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
    ReqSafe F.C st2.origMinVar? rq ∧ ReqMono F.C st2.reqInL rq ∧ ∀ sinp ∈ doneI, ∀ inBuf, F.C.ap.spec.findBuffer? sinp.orig.buffer = some inBuf →
      inBuf.sym ∉ F.C.ap.spec.inputs → inBuf.constant.isNone = true →
      let rawIn := computeInputBounds F.sf.toFunc sinp.toFuncInput outBoxes
      rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧ ∃ rqBox, getBoxAssoc rq inBuf.sym = some rqBox ∧ ∀ fnEnv env, BoxStripSub fnEnv env rawIn rqBox
  have hRq1Inv : PInL F.sf.inputs rq1 := by
    refine foldlM_except_inv (P := PInL) F.sf.inputs st2.reqInL rq1 ⟨hRqSafeInit, fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, by simp⟩ ?_ hRq1
    intro doneI sinp remI rqA rqB hSplitI ⟨hSafeI, hMonoI, hDoneI⟩ hStI
    have hsinpMem : sinp ∈ F.sf.inputs := by rw [hSplitI]; simp
    cases hfb : F.C.ap.spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hStI | some inBuf =>
    simp only [hfb] at hStI; have hInMem := (findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mp hfb
    by_cases hInt : (!(inBuf.sym ∈ F.C.ap.spec.inputs) && inBuf.constant.isNone) = true
    · simp only [hInt, ↓reduceIte] at hStI
      have hni : inBuf.sym ∉ F.C.ap.spec.inputs := by simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hInt; exact hInt.1
      have hnc : inBuf.constant.isNone = true := (Bool.and_eq_true .. |>.mp hInt).2
      set rawIn := computeInputBounds F.sf.toFunc sinp.toFuncInput outBoxes
      split at hStI; · cases hStI
      rename_i hBad; simp only [Except.ok.injEq] at hStI; subst rqB; simp only [Bool.or_eq_true, bne_iff_ne, Bool.not_eq_true', not_or] at hBad
      have hRawLen : rawIn.length = inBuf.dims.length := by have := hBad.1; omega
      have hRawBnd : isBoundedBox rawIn = true := by cases h0 : isBoundedBox rawIn with | true => rfl | false => exact absurd h0 hBad.2
      obtain ⟨hSafeB, hMonoStep, hNewRaw⟩ := unionBoxAssoc_pres F.C hInMem.1 hni hnc ⟨F.sf.orig, F.hfMem, sinp.orig, (sanFunc_input_safe F.C.hsfr F.hsfMem hsinpMem).1, hInMem.2.symm⟩
        hSafeI hRawLen (computeInputBounds_safe_withOMV F.C.ha F.C.hrLt F.hsfMem hsinpMem hOutSafe) hRawBnd
      exact ⟨hSafeB, reqMono_trans hMonoI hMonoStep, fun x hx inB hinB hniX hncX => (List.mem_append.mp hx).elim
        (fun hxd => let ⟨hl, hb, mB, hm, hS1⟩ := hDoneI x hxd inB hinB hniX hncX; let ⟨nB, hn, hS2⟩ := hMonoStep inB ((findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mp hinB).1 mB hm
          ⟨hl, hb, nB, hn, fun fnEnv env => hS2 fnEnv env _ (hS1 fnEnv env)⟩)
        (fun hx1 => by simp at hx1; subst hx1; rw [hfb, Option.some.injEq] at hinB; subst inB; exact ⟨hRawLen, hRawBnd, hNewRaw⟩)⟩
    · simp only [hInt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStI; subst rqB
      exact ⟨hSafeI, hMonoI, fun x hx inB hinB hniX hncX => (List.mem_append.mp hx).elim (hDoneI x · inB hinB hniX hncX)
        (fun hx1 => by simp at hx1; subst hx1; rw [hfb, Option.some.injEq] at hinB; subst inB; simp [hniX, hncX] at hInt)⟩
  obtain ⟨hRq1Safe, hRq1Mono, hRq1Done⟩ := hRq1Inv
  suffices ∃ rq2, stB = { st2 with reqInL := rq2 } ∧ ReqSafe F.C st2.origMinVar? rq2 ∧ ReqMono F.C rq1 rq2 ∧
      (∀ copyOp o ob padInp padBuf, F.sf.orig.kind = .copy copyOp true → F.sf.orig.outputs = [o] → outBoxes = [ob] → F.sf.inputs[1]? = some padInp →
        F.C.ap.spec.findBuffer? padInp.orig.buffer = some padBuf → padBuf.sym ∉ F.C.ap.spec.inputs → padBuf.constant.isNone = true →
        ∃ rqPad, getBoxAssoc rq2 padBuf.sym = some rqPad ∧ ∀ fnEnv env, BoxStripSub fnEnv env (ob.take padBuf.dims.length) rqPad) by
    obtain ⟨rq2, hStEq, hS2, hM2, hPad2⟩ := this
    exact ⟨rq2, hStEq, hOutMap, hS2, reqMono_trans hRq1Mono hM2, ⟨fun sinp hsinp inBuf hfb hni hnc =>
      let ⟨hl, hb, rq0, hrq0, hS0⟩ := hRq1Done sinp hsinp inBuf hfb hni hnc
      let ⟨rqN, hrqN, hSN⟩ := hM2 inBuf ((findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mp hfb).1 rq0 hrq0
      ⟨hl, hb, rqN, hrqN, fun fnEnv env => hSN fnEnv env _ (hS0 fnEnv env)⟩, hPad2⟩⟩
  split at hPad
  · rename_i copyOp s0 padInp ob hKind hIns
    cases hfbP : F.C.ap.spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hPad | some padBuf =>
    simp only [hfbP] at hPad; have hPadMem := (findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mp hfbP
    by_cases hIntP : (!(padBuf.sym ∈ F.C.ap.spec.inputs) && padBuf.constant.isNone) = true
    · simp only [hIntP, ↓reduceIte] at hPad
      have hniP : padBuf.sym ∉ F.C.ap.spec.inputs := by simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hIntP; exact hIntP.1
      have hncP : padBuf.constant.isNone = true := (Bool.and_eq_true .. |>.mp hIntP).2
      set padDemand := ob.take padBuf.dims.length
      split at hPad; · cases hPad
      rename_i hBadP; simp only [Except.ok.injEq] at hPad; simp only [Bool.or_eq_true, bne_iff_ne, Bool.not_eq_true', not_or] at hBadP
      have hPadLen : padDemand.length = padBuf.dims.length := by have := hBadP.1; omega
      have hPadBnd : isBoundedBox padDemand = true := by cases h0 : isBoundedBox padDemand with | true => rfl | false => exact absurd h0 hBadP.2
      obtain ⟨hS2, hM2, hNew2⟩ := unionBoxAssoc_pres F.C hPadMem.1 hniP hncP
        ⟨F.sf.orig, F.hfMem, padInp.orig, (sanFunc_input_safe F.C.hsfr F.hsfMem (hIns ▸ List.mem_cons_of_mem _ List.mem_cons_self)).1, hPadMem.2.symm⟩
        hRq1Safe hPadLen (boxSafe_take (hOutSafe ob List.mem_cons_self) _) hPadBnd
      exact ⟨_, hPad.symm, hS2, hM2, fun _ _ ob' padInp' padBuf' _ _ hob' hgetP hfbP' _ _ => by
        simp only [List.cons.injEq, and_true] at hob'; subst ob'; rw [hIns] at hgetP; simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP; subst padInp'
        rw [hfbP, Option.some.injEq] at hfbP'; subst padBuf'; exact hNew2⟩
    · simp only [hIntP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hPad
      exact ⟨_, hPad.symm, hRq1Safe, fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ padInp' padBuf' _ _ _ hgetP hfbP' hniP' hncP' => by
        rw [hIns] at hgetP; simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP; subst padInp'; rw [hfbP, Option.some.injEq] at hfbP'; subst padBuf'; simp [hniP', hncP'] at hIntP⟩
  · rename_i hNoMatch; simp only [Except.ok.injEq] at hPad
    exact ⟨_, hPad.symm, hRq1Safe, fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun copyOp _ ob _ _ hk _ hob _ _ _ _ => by
      obtain ⟨_, _, hPadS, _⟩ := F.C.hv.copy_struct F.sf.orig F.hfMem copyOp true hk; obtain ⟨_, _, _, _, _, hInEq, _⟩ := hPadS rfl
      have hLen : F.sf.inputs.length = 2 := by have := F.C.hsfr.inputs_len F.sf F.hsfMem; rw [hInEq] at this; exact this
      rcases hIns : F.sf.inputs with _ | ⟨s0, _ | ⟨s1, _ | _⟩⟩ <;> simp [hIns] at hLen; exact False.elim (hNoMatch copyOp s0 s1 ob hk hIns hob)⟩

private theorem slideLoopFunc_step (F : FuncCtx) {stB : LoopFoldState}
    (hStep : slideLoopFunc F.C.ap F.C.sa F.origLB F.C.crops F.C.parRaw F.C.parCur F.C.ancOMV F.stA F.fid = .ok stB) :
    FoldStepInv F.C F.origLB F.rawMap0 F.curMap0 (F.done ++ [F.fid]) stB := by
  unfold slideLoopFunc at hStep; simp only [bind, Except.bind, F.hFindSf] at hStep
  split at hStep; · cases hStep
  rename_i p1 hStep1; rcases p1 with ⟨rawMap1, curMap1⟩; dsimp only at hStep
  have h1 := step1_finalize_outputs F hStep1; have h2 := step2_slide_outputs F h1
  set stepTotalOk := isTotalArithExpr F.C.sa.step && exprAlwaysInt F.C.ap 0 [] F.C.sa.step
  set st2 := F.sf.orig.outputs.foldl (slideFuncOutputStep F.C.ap F.C.sa F.origLB.min F.C.crops F.C.ancOMV F.sf.orig stepTotalOk) { F.stA with rawMap := rawMap1, curMap := curMap1 }
  split at hStep; · cases hStep
  rename_i outBoxes hOutB
  split at hStep; · cases hStep
  rename_i rq1 hRq1
  obtain ⟨rq2, rfl, hOutMap, hRq2Safe, hRq2Mono, hFuncCov⟩ := step3_propagate_reqs F h2 hOutB hRq1 hStep
  have hAgreeDone2 : ∀ v, F.C.finPred F.done v → getBoxAssoc st2.rawMap v = getBoxAssoc F.stA.rawMap v ∧ getBoxAssoc st2.curMap v = getBoxAssoc F.stA.curMap v := fun v hvFin =>
    have hNotSf : ∀ o ∈ F.sf.orig.outputs, o.buffer ≠ v := fun o ho heq => F.out_disj_done ho (heq ▸ hvFin)
    ⟨h2.raw_eq ▸ (h1.pres v (.inr (.inr hNotSf))).1, (h2.presOut v hNotSf).1.trans (h1.pres v (.inr (.inr hNotSf))).2⟩
  have hMapEqDone : ∀ fid' ∈ F.done, ∀ sg, F.C.ap.findSanFunc? fid' = some sg →
      sg.orig.outputs.mapM (fun o => getBoxAssoc st2.curMap o.buffer) = sg.orig.outputs.mapM (fun o => getBoxAssoc F.stA.curMap o.buffer) :=
    fun fid' hInD sg hfs => mapM_option_congr fun o ho => (hAgreeDone2 o.buffer ⟨fid', hInD, sg, hfs, o, ho, rfl⟩).2
  exact {
    shift_nn := le_trans F.hPA.shift_nn h2.sh_ge, nxt_ge := le_trans F.hPA.nxt_ge h2.nxt_ge, omv_rng := h2.omv_rng,
    maps := h2.maps, presCur := h2.pres0, reqSafe := hRq2Safe, bufFolds := h2.bufFolds, deferred := h2.deferred, slideMono := h2.slideMono,
    presRaw := fun v hv' => by
      rw [h2.raw_eq, (h1.pres v (hv'.imp id (fun h => h.imp id (fun h3 o ho heq => h3 ⟨F.fid, List.mem_append_right _ List.mem_cons_self, F.sf, F.hFindSf, o, ho, heq⟩)))).1]
      exact F.hPA.presRaw v (hv'.imp id (fun h => h.imp id (fun h3 hF => h3 (F.C.finPred_mono hF))))
    reqCov := fun fid' hfid' sg hfs obs hobs => (List.mem_append.mp hfid').elim
      (fun hInD => funcReqCov_mono (F.hPA.reqCov fid' hInD sg hfs obs (hMapEqDone fid' hInD sg hfs ▸ hobs)) (h2.req_eq ▸ hRq2Mono))
      (fun hEqF => by simp at hEqF; subst hEqF; rw [F.hFindSf, Option.some.injEq] at hfs; subst sg; rw [hOutMap, Option.some.injEq] at hobs; subst obs; exact hFuncCov)
    outCov := fun fid' hfid' sf' hfsf' o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB fidG hfidG sg hfsG obs hobs => by
      have hb'Mem := (findBuffer?_eq_some_iff F.C.hv.buf_syms_nodup).mp hfb'
      have hFinB' : F.C.finPred (F.done ++ [F.fid]) b'.sym := ⟨fid', hfid', sf', hfsf', o', ho', hb'Mem.2.symm⟩
      rcases List.mem_append.mp hfidG with hGInD | hGEqF
      · rw [hMapEqDone fidG hGInD sg hfsG] at hobs
        rcases List.mem_append.mp hfid' with hFInD | hFEqF
        · rw [(hAgreeDone2 o'.buffer ⟨fid', hFInD, sf', hfsf', o', ho', rfl⟩).1] at hrawB
          exact F.hPA.outCov fid' hFInD sf' hfsf' o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB fidG hGInD sg hfsG obs hobs
        · simp at hFEqF; subst hFEqF; rw [F.hFindSf, Option.some.injEq] at hfsf'; subst sf'; rw [h2.raw_eq] at hrawB
          have hNotInB' := F.C.not_in_of_out F.hfMem ho' hb'Mem.2; have hNotConstB' := F.C.not_const_of_out hb'Mem.1 F.hfMem ho' hb'Mem.2
          obtain ⟨hInG, hPadG⟩ := F.hPA.reqCov fidG hGInD sg hfsG obs hobs
          exact ⟨fun sinp hsinp hEqSym => let ⟨hLenIn, hBndIn, rqB, hrqB, hStrip⟩ := hInG sinp hsinp b' (by rw [hEqSym, hb'Mem.2]; exact hfb') hNotInB' hNotConstB'
              ⟨hLenIn, hBndIn, fun fnEnv env => h1.reqCov o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB rqB _ (hb'Mem.2 ▸ hrqB) fnEnv env (hStrip fnEnv env)⟩,
            fun copyOp oG ob padInp hk hoG hob hgetP hEqSym fnEnv env => let ⟨rqP, hrqP, hStrip⟩ := hPadG copyOp oG ob padInp b' hk hoG hob hgetP (by rw [hEqSym, hb'Mem.2]; exact hfb') hNotInB' hNotConstB'
              h1.reqCov o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB rqP _ (hb'Mem.2 ▸ hrqP) fnEnv env (hStrip fnEnv env)⟩
      · simp at hGEqF; subst hGEqF; rw [F.hFindSf, Option.some.injEq] at hfsG; subst sg
        exact ⟨fun sinp hsinp hEqSym => absurd (hEqSym ▸ hFinB') (F.input_not_done_or_self hsinp),
          fun _ _ _ padInp _ _ _ hgetP hEqSym => absurd (hEqSym ▸ hFinB') (F.input_not_done_or_self (List.mem_of_getElem? hgetP))⟩ }

/-! ### Phase 3: Wrap-Up (`finalLoopBounds`, `PrevBufFoldsInv`, flush helper) -/

private theorem certify_finalLoopBounds (C : LoopCtx) {origLB : IntervalExpr} {curShift : Int}
    (hSafe : IntervalSafe (OkVarWithOMV C.ap C.par C.ancOMV) origLB) (hBnd : isBoundedInterval origLB = true) :
    let finalLB : IntervalExpr := if curShift > 0 then ⟨origLB.min.map (fun m => .sub m (.const curShift)), origLB.max⟩ else origLB
    IntervalSafe (OkVarWithOMV C.ap C.par C.ancOMV) finalLB ∧ isBoundedInterval finalLB = true ∧
    (∀ fnEnv env oLo oHi, evalPureInterval fnEnv env origLB = .ok (some oLo, some oHi) → ∃ lLo, evalPureInterval fnEnv env finalLB = .ok (some lLo, some oHi) ∧ lLo ≤ oLo) ∧
    (∀ fnEnv env lLo lHi, evalPureInterval fnEnv env finalLB = .ok (some lLo, some lHi) → ∃ oLo, evalPureInterval fnEnv env origLB = .ok (some oLo, some lHi) ∧ lLo ≤ oLo) := by
  intro finalLB; rcases origLB with ⟨_ | oMin, _ | oMax⟩ <;> simp [isBoundedInterval] at hBnd
  refine ⟨by dsimp only [finalLB]; split <;> [exact ⟨fun e he => by simp at he; subst he; exact exprSafe_binOp (hSafe.1 oMin rfl) (exprSafe_const _ curShift), hSafe.2⟩; exact hSafe],
    by dsimp only [finalLB]; split <;> rfl, fun fnEnv env oLo oHi hEvO => ?_, fun fnEnv env lLo lHi hEvF => ?_⟩
  · dsimp only [finalLB]; split
    · rw [evalPureInterval_iff] at hEvO; dsimp only [OptEndpointEval] at hEvO
      refine ⟨oLo - curShift, (evalPureInterval_iff ..).mpr ⟨?_, hEvO.2⟩, by omega⟩
      dsimp only [OptEndpointEval]; simp only [Option.map_some, Expr.sub]; rw [evalPureInt_binOp rfl hEvO.1 (evalPureInt_const ..)]; rfl
    · exact ⟨oLo, hEvO, le_rfl⟩
  · dsimp only [finalLB] at hEvF; split at hEvF
    · rw [evalPureInterval_iff] at hEvF
      obtain ⟨oLo, k, hEvO1, hEvK, hEqSub⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) rfl hEvF.1
      rw [evalPureInt_const, Except.ok.injEq] at hEvK; subst k; simp only [evalIntBinOp] at hEqSub
      exact ⟨oLo, (evalPureInterval_iff ..).mpr ⟨hEvO1, hEvF.2⟩, by omega⟩
    · exact ⟨lLo, hEvF, le_rfl⟩

private theorem certify_prevBufFoldsInv (C : LoopCtx) {origLB : IntervalExpr} {st1 : LoopFoldState} {bufFoldsFinal : List BufferFoldInfo}
    (hShFin : 0 ≤ st1.curShift) (hOmvRngFin : ∀ mv, st1.origMinVar? = some mv → C.nextVarId0 ≤ mv.id ∧ mv.id < st1.nextVarId)
    (hOrigSafe : IntervalSafe (OkVarWithOMV C.ap C.par C.ancOMV) origLB)
    (hBufFinal : LoopBufFoldsInv C.ap C.sa origLB C.ancOMV C.prevSfiAt C.prevRawAt C.prevOmvsAt st1.rawMap st1.curMap st1.curShift st1.origMinVar? (C.finPred C.loopFuncs) bufFoldsFinal)
    (hPrevOmvPar : ∀ k, k < C.r → k = C.par → C.prevOmvsAt k = C.ancOMV) :
    let finalLB : IntervalExpr := if st1.curShift > 0 then ⟨origLB.min.map (fun m => .sub m (.const st1.curShift)), origLB.max⟩ else origLB
    let sfi : ScopeFoldInfo := { ref := C.r, origLoopBounds := origLB, loopBounds := finalLB, origMinVar? := st1.origMinVar?, dataParallel := st1.dataParallel, rawBounds := st1.rawMap, curBounds := st1.curMap }
    PrevBufFoldsInv C.ap C.r (fun k => if k == C.r then some sfi else C.prevSfiAt k)
      (fun k v => if k == C.r then getBoxAssoc sfi.rawBounds v else C.prevRawAt k v)
      (fun k => if k == C.r then C.omv sfi.origMinVar? else if k == C.par then C.ancOMV else C.prevOmvsAt k) bufFoldsFinal := by
  intro finalLB sfi
  set sfiAt' := fun k => if k == C.r then some sfi else C.prevSfiAt k
  set rawAt' := fun k v => if k == C.r then getBoxAssoc sfi.rawBounds v else C.prevRawAt k v
  set omvsAt' := fun k => if k == C.r then C.omv sfi.origMinVar? else if k == C.par then C.ancOMV else C.prevOmvsAt k
  have hOmvsLt : ∀ k, k < C.r → omvsAt' k = C.prevOmvsAt k := fun k hlt => by
    dsimp only [omvsAt']; rw [beq_false_of_ne (Nat.ne_of_lt hlt)]; simp only [Bool.false_eq_true, ↓reduceIte]; split <;> [exact (hPrevOmvPar k hlt (beq_iff_eq.mp ‹_›)).symm; rfl]
  refine ⟨hBufFinal.1, fun b hb => ?_⟩
  obtain ⟨bf, hF, hSym, hLen, hExt, hNoProd, hFolds, hSlide⟩ := hBufFinal.2 b hb
  refine ⟨bf, hF, hSym, hLen, hExt, hNoProd, fun d fi hFi => ?_, fun si hSi => ?_⟩
  · obtain ⟨h1, h2, hDFlt, hDFeq, hAncSi⟩ := hFolds d fi hFi; refine ⟨h1, h2, ?_, hAncSi⟩
    by_cases hlt : fi.loopRef < C.r
    · have hDF := hDFlt hlt; unfold DimFoldValidAt at hDF ⊢
      rwa [show rawAt' fi.loopRef b.sym = C.prevRawAt fi.loopRef b.sym by dsimp only [rawAt']; rw [beq_false_of_ne (Nat.ne_of_lt hlt)]; rfl, hOmvsLt fi.loopRef hlt]
    · have hEqR : fi.loopRef = C.r := by dsimp [LoopRef, LoopCtx.r] at *; omega
      have hDF := (hDFeq hEqR).2; unfold DimFoldValidAt at hDF ⊢; rw [hEqR] at hDF ⊢; dsimp only [rawAt', omvsAt', sfi]; simp only [beq_self_eq_true, ↓reduceIte]; exact hDF
  · obtain ⟨h1, h2, hSVlt, hSVeq⟩ := hSlide si hSi; refine ⟨h1, h2, ?_⟩
    by_cases hlt : si.loopRef < C.r
    · have hSV := hSVlt hlt; have hParSiLt : C.ap.spec.loops.parentOf si.loopRef < C.r := Nat.lt_trans (LoopNest.parentOf_lt C.hv.tree_wf (Nat.ne_of_gt h1) (Nat.lt_trans hlt C.hrLt)) hlt
      unfold SlideValidAt at hSV ⊢; rwa [show sfiAt' si.loopRef = C.prevSfiAt si.loopRef by dsimp only [sfiAt']; rw [beq_false_of_ne (Nat.ne_of_lt hlt)]; rfl, hOmvsLt _ hParSiLt]
    · have hEqR : si.loopRef = C.r := by dsimp [LoopRef, LoopCtx.r] at *; omega
      have hPend := (hSVeq hEqR).2; unfold SlideValidAt; rw [hEqR]
      have hParNeR : (C.par == C.r) = false := beq_false_of_ne (Nat.ne_of_lt C.hParLt)
      dsimp only [sfiAt', omvsAt']; simp only [beq_self_eq_true, ↓reduceIte]
      have hClauses := slidePending_to_valid_clauses C.ha C.hr1 C.hrLt C.hLvEq (fun p hp => (C.hAncRange p hp).1) (fun p hp => Nat.ne_of_lt (C.hAncLtR p hp)) hShFin
        (fun mv hmv => ⟨le_trans C.hNxt0Ge (hOmvRngFin mv hmv).1, fun p hp heq => by have := C.hAncRange p hp; have := hOmvRngFin mv hmv; rw [heq] at *; omega⟩)
        hOrigSafe (fun mv hmv p hp => by have := hOmvRngFin mv hmv; have := C.hAncRange p hp; omega) hPend
      refine ⟨C.hr1, C.hrLt, hPend.1, hPend.2.1, hPend.2.2.1, hPend.2.2.2.1, fun sa' sfi' rawB curB hSa' hSfi' hRaw hCur => ?_⟩
      rw [C.hFindSa, Option.some.injEq] at hSa'; simp only [Option.some.injEq] at hSfi'; subst sa' sfi'
      obtain ⟨hOth, rawD, curD, hGD1, hGD2, hMain⟩ := hClauses rawB curB hRaw hCur
      refine ⟨hOth, rawD, curD, hGD1, hGD2, fun fnEnv parEnv stepVal lbLo lbHi hParEnv hEvSt hStPos hEvLB => ?_⟩
      have hM := hMain fnEnv parEnv stepVal lbLo lbHi (by simpa only [hParNeR, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte] using hParEnv) hEvSt hStPos hEvLB
      dsimp only [slideBaseEnv, sfi] at hM ⊢; cases hO : st1.origMinVar? <;> rw [hO] at hM <;> exact hM

private theorem slideMono_of_bind_eq {C : LoopCtx} {bfs1 bfs2 : List BufferFoldInfo}
    (hSM : SlideMono C bfs1) (hEq : ∀ v, (findBufFoldList? bfs2 v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?)) :
    SlideMono C bfs2 ∧ ∀ v, (∀ bf si, findBufFoldList? bfs2 v = some bf → bf.slideInfo? = some si → ¬ C.ap.spec.loops.Ancestor si.loopRef C.r) →
      ∀ bf si, findBufFoldList? bfs1 v = some bf → bf.slideInfo? = some si → ¬ C.ap.spec.loops.Ancestor si.loopRef C.r := by
  refine ⟨⟨fun v bf0 si hF0 hS0 => ?_, fun v bf1 si hF1 hS1 => ?_⟩, fun v hNS bf si hF hS => ?_⟩
  · obtain ⟨bf1, hF1, hS1⟩ := hSM.1 v bf0 si hF0 hS0; have h := hEq v; rw [hF1, Option.bind_some, hS1] at h
    cases hFF : findBufFoldList? bfs2 v with | none => simp [hFF] at h | some bfF => rw [hFF, Option.bind_some] at h; exact ⟨bfF, rfl, h⟩
  · have h := hEq v; rw [hF1, Option.bind_some, hS1] at h
    cases hFS : findBufFoldList? bfs1 v with | none => simp [hFS] at h | some bfS => rw [hFS, Option.bind_some] at h; exact hSM.2 v bfS si hFS h.symm
  · have h := hEq v; rw [hF, Option.bind_some, hS] at h
    cases hFF : findBufFoldList? bfs2 v with | none => simp [hFF] at h | some bfF => rw [hFF, Option.bind_some] at h; exact hNS bfF si hFF h

end LoopProofHelpers

/-- Certify `slideAndFoldOneLoop` for a single non-root loop `r = sa.ref` (`1 ≤ r < loops.size`). -/
theorem slideAndFoldOneLoop_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    {parRaw parCur : List (Var × BoxExpr)}
    {ancOMV : List (LoopRef × Var)}
    {prevSfiAt : LoopRef → Option ScopeFoldInfo}
    {prevRawAt : LoopRef → Var → Option BoxExpr}
    {prevOmvsAt : LoopRef → List (LoopRef × Var)}
    {bufFolds0 : List BufferFoldInfo} {nextVarId0 : Nat}
    {sfi : ScopeFoldInfo} {bufFoldsFinal : List BufferFoldInfo} {nextVarIdFinal : Nat}
    (hNxt0Ge : ap.nextVarId ≤ nextVarId0)
    (hAncRange : ∀ p ∈ ancOMV, ap.nextVarId ≤ p.2.id ∧ p.2.id < nextVarId0)
    (hAncLtR : ∀ p ∈ ancOMV, p.1 < sa.ref)
    (hAncAnc : ∀ p ∈ ancOMV, spec.loops.Ancestor p.1 (spec.loops.parentOf sa.ref))
    (hParComplete : ∀ b ∈ spec.buffers,
      ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
        pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap (spec.loops.parentOf sa.ref) ancOMV) pRaw ∧
        BoxSafe (OkVarWithOMV ap (spec.loops.parentOf sa.ref) ancOMV) pCur ∧
        (b.sym ∉ spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true ∧
          ∀ fnEnv env, BoxEvalCovers fnEnv env pCur pRaw))
    (hParNoSlideEq : ∀ b ∈ spec.buffers,
      (∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si →
        ¬ spec.loops.Ancestor si.loopRef (spec.loops.parentOf sa.ref)) →
      getBoxAssoc parCur b.sym = getBoxAssoc parRaw b.sym)
    (hPrevBufs : PrevBufFoldsInv ap (sa.ref - 1) prevSfiAt prevRawAt prevOmvsAt bufFolds0)
    (hRun : slideAndFoldOneLoop ap sa parRaw parCur ancOMV bufFolds0 nextVarId0 =
      .ok (sfi, bufFoldsFinal, nextVarIdFinal)) :
    let r := sa.ref
    let par := spec.loops.parentOf r
    let curOMV := match sfi.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
    let sfiAt' : LoopRef → Option ScopeFoldInfo := fun k => if k == r then some sfi else prevSfiAt k
    let rawAt' : LoopRef → Var → Option BoxExpr := fun k v => if k == r then getBoxAssoc sfi.rawBounds v else prevRawAt k v
    let omvsAt' : LoopRef → List (LoopRef × Var) := fun k => if k == r then curOMV else if k == par then ancOMV else prevOmvsAt k
    sfi.ref = r ∧
    nextVarId0 ≤ nextVarIdFinal ∧
    (∀ mv, sfi.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < nextVarIdFinal) ∧
    -- `origLoopBounds` & `loopBounds` properties
    IntervalSafe (OkVarWithOMV ap par ancOMV) sfi.origLoopBounds ∧
    isBoundedInterval sfi.origLoopBounds = true ∧
    IntervalSafe (OkVarWithOMV ap par ancOMV) sfi.loopBounds ∧
    isBoundedInterval sfi.loopBounds = true ∧
    (∀ fnEnv env oLo oHi,
      evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some oHi) →
      ∃ lLo, evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some oHi) ∧ lLo ≤ oLo) ∧
    (∀ fnEnv env lLo lHi,
      evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some lHi) →
      ∃ oLo, evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some lHi) ∧ lLo ≤ oLo) ∧
    (∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
      ∀ pCur piv, getBoxAssoc parCur buf = some pCur → pCur[dim]? = some piv →
        ∀ fnEnv env lbLo lbHi,
          evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
            OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)) ∧
    -- `rawBounds` & `curBounds` completeness and relation to parent
    (∀ b ∈ spec.buffers,
      ∃ rawB curB, getBoxAssoc sfi.rawBounds b.sym = some rawB ∧ getBoxAssoc sfi.curBounds b.sym = some curB ∧
        rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap r curOMV) rawB ∧ BoxSafe (OkVarWithOMV ap r curOMV) curB ∧
        (b.sym ∉ spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
    (∀ b ∈ spec.buffers, ∀ pRaw pCur rawB curB,
      getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
      getBoxAssoc sfi.rawBounds b.sym = some rawB → getBoxAssoc sfi.curBounds b.sym = some curB →
      (b.sym ∉ spec.inputs → ∀ fnEnv env,
        BoxEvalCovers fnEnv env rawB pRaw ∧
        BoxEvalCovers fnEnv env curB rawB ∧
        BoxEvalCovers fnEnv env curB pCur) ∧
      (∀ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r →
        ∃ pRawIv pCurIv, pRaw[dim]? = some pRawIv ∧ pCur[dim]? = some pCurIv ∧
          let tile : IntervalExpr :=
            ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
          rawB = pRaw.set dim (IntervalExpr.intersect pRawIv tile) ∧
          curB = pCur.set dim (IntervalExpr.intersect pCurIv tile)) ∧
      ((∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
        ((b.sym ∈ spec.outputs ∨
          ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (ap.resolved.computeAt f.id)) →
          rawB = pRaw ∧ curB = pCur) ∧
        (b.sym ∉ spec.outputs → b.constant.isNone = true →
          (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
          (rawB = pRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
          (curB = pCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
            curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) pCur))) ∧
      (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
        (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
        ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
          ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
            ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc sfi.curBounds o.buffer) = some outBoxes →
              (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn pRaw rawB) ∧
              (∀ copyOp o ob padInp,
                sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) pRaw rawB)) ∧
      ((∀ bf si, findBufFoldList? bufFoldsFinal b.sym = some bf → bf.slideInfo? = some si →
          ¬ spec.loops.Ancestor si.loopRef r) → curB = rawB) ∧
      (b.sym ∉ spec.inputs →
        ∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si →
          spec.loops.Ancestor si.loopRef r →
          ∀ fnEnv env eRaw eParCur eCur,
            evalPureBox fnEnv env rawB = .ok eRaw →
            evalPureBox fnEnv env pCur = .ok eParCur →
            evalPureBox fnEnv env curB = .ok eCur →
            ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
              MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c)) ∧
    -- `bufFoldsFinal` monotonicity on `slideInfo?` and updated `PrevBufFoldsInv`
    (∀ v bf0 si, findBufFoldList? bufFolds0 v = some bf0 → bf0.slideInfo? = some si →
      ∃ bf1, findBufFoldList? bufFoldsFinal v = some bf1 ∧ bf1.slideInfo? = some si) ∧
    (∀ v bf1 si, findBufFoldList? bufFoldsFinal v = some bf1 → bf1.slideInfo? = some si →
      (∃ bf0, findBufFoldList? bufFolds0 v = some bf0 ∧ bf0.slideInfo? = some si) ∨ si.loopRef = r) ∧
    ((∀ k, k < r → k = par → prevOmvsAt k = ancOMV) →
      PrevBufFoldsInv ap r sfiAt' rawAt' omvsAt' bufFoldsFinal) := by
  have hspec := ha.spec_eq; subst hspec
  let C : LoopCtx := ⟨ap, sa, parRaw, parCur, ancOMV, prevSfiAt, prevRawAt, prevOmvsAt, bufFolds0, nextVarId0,
    ha, hr1, hrLt, hFindSa, hNxt0Ge, hAncRange, hAncLtR, hAncAnc, hParComplete, hParNoSlideEq, hPrevBufs⟩
  unfold slideAndFoldOneLoop at hRun; simp only [bind, Except.bind] at hRun
  split at hRun <;> [cases hRun; rename_i lBounds? hFoldLB]
  cases lBounds? with | none => cases hRun | some origLB =>
  dsimp only at hRun
  split at hRun <;> [cases hRun; rename_i rawMap0 hRaw0]
  split at hRun <;> [cases hRun; rename_i curMap0 hCur0]
  split at hRun <;> [cases hRun; rename_i st1 hFoldLF]
  simp only [Except.ok.injEq, Prod.mk.injEq] at hRun; obtain ⟨rfl, rfl, rfl⟩ := hRun
  obtain ⟨hOrigSafe, hOrigBnd, hOrigCov⟩ := certify_origLoopBounds C hFoldLB
  have hR0 := certify_initCrop C (fun b hb => let ⟨pR, _, h1, _, h3, _, h5, _, h7⟩ := hParComplete b hb; ⟨pR, h1, h3, h5, fun h => (h7 h).1⟩) hRaw0
  have hC0 := certify_initCrop C (fun b hb => let ⟨_, pC, _, h2, _, h4, _, h6, h7⟩ := hParComplete b hb; ⟨pC, h2, h4, h6, fun h => (h7 h).2.1⟩) hCur0
  have hFin : FoldStepInv C origLB rawMap0 curMap0 C.loopFuncs st1 :=
    foldlM_except_inv C.loopFuncs _ st1 (foldStepInv_init C hR0 hC0) (fun done fid rem stA stB hSplit hPA hStep => by
      cases hFindSf : ap.findSanFunc? fid with
      | none => simp [slideLoopFunc, hFindSf, bind, Except.bind] at hStep
      | some sf => exact slideLoopFunc_step ⟨C, origLB, rawMap0, curMap0, done, rem, fid, sf, stA, hSplit, hFindSf, hPA⟩ hStep) hFoldLF
  set bufFoldsF := if !st1.dataParallel then st1.deferredFolds.foldl (fun bfs (sym, d, ff) => match findBufFoldList? bfs sym with
      | some bf => if ((bf.foldFactors[d]?).bind id).isNone && bf.slideInfo?.isNone then setDimFoldList bfs sym d ⟨ff, ff, sa.ref⟩ else bfs
      | none => bfs) st1.bufFolds else st1.bufFolds
  have hBufF : LoopBufFoldsInv ap sa origLB ancOMV prevSfiAt prevRawAt prevOmvsAt st1.rawMap st1.curMap st1.curShift st1.origMinVar? (C.finPred C.loopFuncs) bufFoldsF := by
    dsimp only [bufFoldsF]; split <;> [exact flushDeferredFolds_props ha hr1 hrLt hFindSa C.hLvEq hFin.bufFolds hFin.deferred; exact hFin.bufFolds]
  obtain ⟨⟨hSlM1, hSlM2⟩, hNSBridge⟩ := slideMono_of_bind_eq hFin.slideMono (bfs2 := bufFoldsF) (by
    dsimp only [bufFoldsF]; split <;> [exact (flushDeferredFolds_slideInfo (hFin.bufFolds.1 ▸ C.hv.buf_syms_nodup) sa.ref st1.deferredFolds).2; exact fun _ => rfl])
  obtain ⟨hFLBSafe, hFLBBnd, hOrigToF, hFToOrig⟩ := certify_finalLoopBounds C hOrigSafe hOrigBnd
  refine ⟨rfl, hFin.nxt_ge, hFin.omv_rng, hOrigSafe, hOrigBnd, hFLBSafe, hFLBBnd, hOrigToF, hFToOrig,
    fun buf dim hCrop pCur piv hpCur hpiv fnEnv env lbLo lbHi hEvLB =>
      let ⟨oLo, hEvO, hLe⟩ := hFToOrig fnEnv env lbLo lbHi hEvLB; let ⟨pLo, pHi, hEvP, hSub⟩ := hOrigCov buf dim hCrop pCur piv hpCur hpiv fnEnv env oLo lbHi hEvO
      ⟨pLo, pHi, hEvP, optIntervalSubset_trans hSub (.inr ⟨by simp [hLe], by simp⟩)⟩,
    fun b hb => (hFin.maps b hb).complete, fun b hb pRaw pCur rawB curB hpR hpC hRawB hCurB => ?_,
    hSlM1, hSlM2, fun hPrevOmvPar => certify_prevBufFoldsInv C hFin.shift_nn hFin.omv_rng hOrigSafe hBufF hPrevOmvPar⟩
  obtain ⟨hCov, hNoSl, hDesc, hUnc⟩ := (hFin.maps b hb).rel pRaw pCur rawB curB hpR hpC hRawB hCurB
  refine ⟨hCov, fun dim hdim => ?_, fun hNotT => ⟨fun hCond => ?_, fun hno hnc hU => hUnc hno hnc hNotT hU⟩,
    fun _ hNotOut _ hNotT f hProd hAncF sg hsgMem hsgInLF outBoxes hOutM => ?_, fun hNS => hNoSl (hNSBridge b.sym hNS), hDesc⟩
  · obtain ⟨pR', pRIv, hpR', hGR, hR0E⟩ := hR0.tiled b.sym dim hdim; obtain ⟨pC', pCIv, hpC', hGC, hC0E⟩ := hC0.tiled b.sym dim hdim
    rw [hpR, Option.some.injEq] at hpR'; rw [hpC, Option.some.injEq] at hpC'; subst pR' pC'
    rw [hFin.presRaw b.sym (.inr (.inl ⟨dim, hdim⟩)), hR0E, Option.some.injEq] at hRawB; rw [hFin.presCur b.sym (.inr (.inl ⟨dim, hdim⟩)), hC0E, Option.some.injEq] at hCurB
    exact ⟨pRIv, pCIv, hGR, hGC, hRawB.symm, hCurB.symm⟩
  · have hUnt : C.untouched C.loopFuncs b.sym := hCond.imp id fun hNoProd => .inr fun ⟨fid, hfid, sf, hfsf, o, ho, heq⟩ => by
      obtain ⟨_, hsfId, hfMem⟩ := C.findSanFunc_spec hfsf; rw [C.hLFEq, List.mem_filter] at hfid
      exact hNoProd sf.orig ((findProducer?_some_iff C.hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, heq⟩) ((LoopNest.isAncestor_iff_Ancestor C.hv.tree_wf (C.hv.func_scopes_valid sf.orig hfMem).2.1).mp (hsfId ▸ hfid.2))
    rw [hFin.presRaw b.sym hUnt, hR0.pres b.sym hNotT, hpR, Option.some.injEq] at hRawB; rw [hFin.presCur b.sym hUnt, hC0.pres b.sym hNotT, hpC, Option.some.injEq] at hCurB; exact ⟨hRawB.symm, hCurB.symm⟩
  · obtain ⟨hfMem, o, ho, hoEq⟩ := (findProducer?_some_iff C.hv.all_out_bufs_nodup).mp hProd
    have hfInLF : f.id ∈ C.loopFuncs := by rw [C.hLFEq, List.mem_filter]; exact ⟨C.hv.order_mem f hfMem, (LoopNest.isAncestor_iff_Ancestor C.hv.tree_wf (C.hv.func_scopes_valid f hfMem).2.1).mpr hAncF⟩
    obtain ⟨sf', hFindSf', hsf'Orig⟩ := ha.sanFuncs_complete f hfMem
    exact hFin.outCov f.id hfInLF sf' hFindSf' o (hsf'Orig ▸ ho) (hoEq ▸ hNotOut) (fun d => hoEq ▸ hNotT d) b pRaw rawB
      ((findBuffer?_eq_some_iff C.hv.buf_syms_nodup).mpr ⟨hb, hoEq.symm⟩) (hoEq ▸ hpR) (hoEq ▸ hRawB) sg.orig.id hsgInLF sg
      ((list_find?_eq_some_of_nodup_key (key := fun s : SanitizedFunc => s.orig.id) ha.sanFuncs_nodup).mpr ⟨hsgMem, rfl⟩) outBoxes hOutM

end Slinky.Builder
