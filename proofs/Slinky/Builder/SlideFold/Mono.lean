/-
Stage 3a completeness monotonicity (slideAndFold_mono_reqBox) and origMinVar? helpers.
-/

module

public import Slinky.Builder.SlideFold.AllLoops

@[expose] public section

namespace Slinky.Builder

/-! ### Stage 3a Completeness Monotonicity (`slideAndFold_mono_reqBox`) -/

/-- Reconstruct `SanFuncsEvalEq` directly from `AnalyzedValid` + `EnvSoundAt`. -/
theorem analyzedValid_sanFuncsEvalEq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    {fnEnv : PureExprEnv} {rootEnv sanEnv : Env}
    (ha : AnalyzedValid spec ap)
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv) :
    SanFuncsEvalEq fnEnv ap.sanitizer rootEnv sanEnv ap.sanFuncs :=
  { inputCrop_eq := fun sf hsf i sinp inp hgi hgo d icS icO hdS hdO =>
      ((ha.sanFuncs_props sf hsf).inputProps i sinp inp hgi hgo).eval_inputCrop_dim hSound d icS icO hdS hdO
    bounds_eq := fun sf hsf i sinp inp hgi hgo {dimBounds} hSoundOut hDL d ivS ivO hdS hdO =>
      ((ha.sanFuncs_props sf hsf).inputProps i sinp inp hgi hgo).eval_intervalBounds
        (dimBounds := dimBounds) hSoundOut hDL d ivS ivO hdS hdO }

/-- Every interval in `box` evaluates cleanly to a bounded integer interval `(some lo, some hi)`. -/
def BoxEvalOk (fnEnv : PureExprEnv) (env : Env) (box : BoxExpr) : Prop :=
  ∀ iv ∈ box, ∃ lo hi : Int, evalPureInterval fnEnv env iv = .ok (some lo, some hi)

private theorem evalPureInterval_emptyAwareUnion_ok {fnEnv : PureExprEnv} {env : Env} {a b : IntervalExpr} {la ha lb hb : Int}
    (haS : IntervalSafe (fun _ => True) a) (hbS : IntervalSafe (fun _ => True) b)
    (hA : evalPureInterval fnEnv env a = .ok (some la, some ha)) (hB : evalPureInterval fnEnv env b = .ok (some lb, some hb)) :
    ∃ lo hi : Int, evalPureInterval fnEnv env (emptyAwareIntervalUnion a b) = .ok (some lo, some hi) := by
  have hU := evalPureInterval_emptyAwareIntervalUnion haS hbS hA hB; unfold optIntervalEmptyAwareUnion at hU; dsimp only at hU; split_ifs at hU <;> exact ⟨_, _, hU⟩

theorem boxEvalOk_of_boxDimSub {fnEnv : PureExprEnv} {env : Env} {box : BoxExpr} {conc : Box}
    (hBnd : isBoundedBox box = true) (hSub : BoxDimSub fnEnv env box conc) :
    BoxEvalOk fnEnv env box := fun iv hiv => by
  obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hiv
  obtain ⟨lo, hi, hEv, _⟩ := boxDimSub_bounded_eval hBnd hSub d iv (conc[d]'(hSub.1 ▸ hd)) (by rw [List.getElem?_eq_getElem hd, hgd]) (List.getElem?_eq_getElem _)
  exact ⟨lo, hi, hEv⟩

theorem boxEvalOk_boxUnion {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr}
    (hLen : a.length = b.length)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (ha : BoxEvalOk fnEnv env a) (hb : BoxEvalOk fnEnv env b) :
    BoxEvalOk fnEnv env (boxUnion a b) := fun iv hiv => by
  simp only [boxUnion, List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨d, hd, rfl⟩
  have hdA : d < a.length := by omega
  have hdB : d < b.length := by omega
  simp only [List.getElem?_eq_getElem hdA, List.getElem?_eq_getElem hdB]
  obtain ⟨_, _, hA⟩ := ha a[d] (List.getElem_mem hdA); obtain ⟨_, _, hB⟩ := hb b[d] (List.getElem_mem hdB)
  exact evalPureInterval_emptyAwareUnion_ok (haS _ (List.getElem_mem hdA)) (hbS _ (List.getElem_mem hdB)) hA hB

theorem optIntervalSubset_intersect_right (la ha lb hb : Int) :
    OptIntervalSubset (optIntervalIntersect (some la, some ha) (some lb, some hb)) (some lb, some hb) :=
  optIntervalIntersect_subset_right (some la, some ha) (some lb, some hb)

theorem boxDimSub_stripAndIntersectReq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hrLt : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {fnEnv : PureExprEnv} {env : Env}
    (hInt : IntEnvWithOMV ap r omvs env)
    {reqB parB : BoxExpr} {conc : Box}
    (hLen : reqB.length = parB.length)
    (hParS : BoxSafe (fun _ => True) parB)
    (hParBnd : isBoundedBox parB = true)
    (hReqEv : BoxEvalOk fnEnv env reqB)
    (hParSub : BoxDimSub fnEnv env parB conc) :
    BoxDimSub fnEnv env (stripAndIntersectReq ap r omvs reqB parB) conc := by
  have hspec := ha.spec_eq; subst hspec
  refine ⟨by rw [stripAndIntersectReq_length, hLen, Nat.max_self, hParSub.1], fun d siv civ hsiv hciv => ?_⟩
  have hdP : d < parB.length := by have := (List.getElem?_eq_some_iff.mp hsiv).1; rw [stripAndIntersectReq_length] at this; omega
  have hdR : d < reqB.length := by omega
  simp only [stripAndIntersectReq, List.getElem?_map, List.getElem?_range (by omega : d < max reqB.length parB.length),
    Option.map_some, Option.some.injEq, List.getElem?_eq_getElem hdR, List.getElem?_eq_getElem hdP] at hsiv; subst siv
  obtain ⟨pLo, pHi, hEvP, hSubP⟩ := boxDimSub_bounded_eval hParBnd hParSub d parB[d] civ (List.getElem?_eq_getElem hdP) hciv
  have ⟨aLo, aHi, hEvA⟩ : ∃ aLo aHi : Int, evalPureInterval fnEnv env (if (isTotalArithInterval (stripEmptyGuardReq reqB[d]) && intervalAlwaysInt ap r omvs (stripEmptyGuardReq reqB[d])) = true then stripEmptyGuardReq reqB[d] else reqB[d]) = .ok (some aLo, some aHi) := by
    split_ifs with hT; · simp_bool at hT; exact evalPureInterval_total_of_alwaysInt ha hrLt hInt hT.1 hT.2
    · exact hReqEv reqB[d] (List.getElem_mem hdR)
  exact ⟨_, evalPureInterval_intersect (hParS parB[d] (List.getElem_mem hdP)) hEvA hEvP, optIntervalSubset_trans (optIntervalSubset_intersect_right aLo aHi pLo pHi) hSubP⟩

theorem boxDimSub_set_slidLo_on {fnEnv : PureExprEnv} {env : Env}
    {rawB curB : BoxExpr} {conc : Box} {d : Nat} {rawLo rawHi slidLo : Expr} {sLo : Int}
    (hRawSub : BoxDimSub fnEnv env rawB conc)
    (hCurSub : BoxDimSub fnEnv env curB conc)
    (hRawBnd : isBoundedBox rawB = true)
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hEvS : evalPureInt fnEnv env slidLo = .ok sLo)
    (hGe : ∀ rLo, evalPureInt fnEnv env rawLo = .ok rLo → rLo ≤ sLo) :
    BoxDimSub fnEnv env (curB.set d ⟨some slidLo, some rawHi⟩) conc := by
  refine ⟨by simp [hCurSub.1], fun dim siv civ hsiv hciv => ?_⟩
  by_cases hdeq : dim = d
  · subst hdeq; rw [List.getElem?_set_self (by have := (List.getElem?_eq_some_iff.mp hGet).1; have := hRawSub.1; have := hCurSub.1; omega), Option.some.injEq] at hsiv; subst siv
    obtain ⟨rLo, rHi, hEvR, hSubR⟩ := boxDimSub_bounded_eval hRawBnd hRawSub dim _ civ hGet hciv
    obtain ⟨hRLo, hRHi⟩ := (evalPureInterval_iff fnEnv env ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mp hEvR
    exact ⟨(some sLo, some rHi), (evalPureInterval_iff ..).mpr ⟨hEvS, hRHi⟩, optIntervalSubset_trans (.inr ⟨by simp [hGe rLo hRLo], by simp⟩) hSubR⟩
  · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hsiv; exact hCurSub.2 dim siv civ hsiv hciv

theorem boxDimSub_set_slidLo {fnEnv : PureExprEnv} {env : Env}
    {rawB : BoxExpr} {conc : Box} {d : Nat} {rawLo rawHi slidLo : Expr} {sLo : Int}
    (hSub : BoxDimSub fnEnv env rawB conc)
    (hBnd : isBoundedBox rawB = true)
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hEvS : evalPureInt fnEnv env slidLo = .ok sLo)
    (hGe : ∀ rLo, evalPureInt fnEnv env rawLo = .ok rLo → rLo ≤ sLo) :
    BoxDimSub fnEnv env (rawB.set d ⟨some slidLo, some rawHi⟩) conc :=
  boxDimSub_set_slidLo_on hSub hSub hBnd hGet hEvS hGe

theorem foldl_inv_rem {α β : Type} {P : List α → β → Prop} {f : β → α → β} :
    ∀ (xs : List α) (init : β),
      P [] init →
      (∀ done x rem acc, xs = done ++ x :: rem → acc = done.foldl f init →
        P done acc → P (done ++ [x]) (f acc x)) →
      P xs (xs.foldl f init) := by
  intro xs init h0 hStep
  suffices ∀ (pref suff : List α) (acc : β), xs = pref ++ suff → acc = pref.foldl f init → P pref acc → P (pref ++ suff) (suff.foldl f acc) by simpa using this [] xs init rfl rfl h0
  intro pref suff; induction suff generalizing pref with
  | nil => intro acc _ _ hP; simpa using hP
  | cons x rest ih =>
    intro acc hEq hAcc hP
    simpa [List.foldl_cons, List.append_assoc] using ih (pref ++ [x]) (f acc x) (by simpa [List.append_assoc] using hEq) (by simp [List.foldl_append, hAcc]) (hStep pref x rest acc hEq hAcc hP)

theorem foldlM_except_inv_rem {α β ε : Type} {P : List α → β → Prop} {f : β → α → Except ε β} :
    ∀ (xs : List α) (init fin : β),
      P [] init →
      (∀ done x rem a b, xs = done ++ x :: rem → P done a → f a x = .ok b →
        rem.foldlM f b = .ok fin → P (done ++ [x]) b) →
      xs.foldlM f init = .ok fin → P xs fin := by
  intro xs init fin h0 hStep hRun
  suffices ∀ (pref suff : List α) (acc : β), xs = pref ++ suff → P pref acc → suff.foldlM f acc = .ok fin → P (pref ++ suff) fin by simpa using this [] xs init rfl h0 hRun
  intro pref suff; induction suff generalizing pref with
  | nil => intro acc _ hP hF; simp only [List.foldlM_nil] at hF; peel_monad at hF; subst fin; simpa using hP
  | cons x rest ih =>
    intro acc hEq hP hF; rw [List.foldlM_cons] at hF; peel_monad at hF; rcases hF with ⟨b, h1, hF⟩
    simpa [List.append_assoc] using ih (pref ++ [x]) b (by simpa [List.append_assoc] using hEq) (hStep pref x rest acc b hEq hP h1 hF) hF

theorem boxDimSub_boxIntersect_right {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr} {conc : Box}
    (hLen : a.length = b.length)
    (hbS : BoxSafe (fun _ => True) b)
    (hbBnd : isBoundedBox b = true)
    (haEv : BoxEvalOk fnEnv env a)
    (hbSub : BoxDimSub fnEnv env b conc) :
    BoxDimSub fnEnv env (boxIntersect a b) conc := by
  refine ⟨by rw [boxIntersect_length, hLen, Nat.max_self, hbSub.1], fun d siv civ hsiv hciv => ?_⟩
  have hdB : d < b.length := by have := (List.getElem?_eq_some_iff.mp hsiv).1; rw [boxIntersect_length] at this; omega
  have hdA : d < a.length := by omega
  simp only [boxIntersect, List.getElem?_map, List.getElem?_range (by omega : d < max a.length b.length),
    Option.map_some, Option.some.injEq, List.getElem?_eq_getElem hdA, List.getElem?_eq_getElem hdB] at hsiv; subst siv
  obtain ⟨aLo, aHi, hEvA⟩ := haEv a[d] (List.getElem_mem hdA)
  obtain ⟨bLo, bHi, hEvB, hSubB⟩ := boxDimSub_bounded_eval hbBnd hbSub d b[d] civ (List.getElem?_eq_getElem hdB) hciv
  exact ⟨_, evalPureInterval_intersect (hbS b[d] (List.getElem_mem hdB)) hEvA hEvB, optIntervalSubset_trans (optIntervalSubset_intersect_right aLo aHi bLo bHi) hSubB⟩

/-! #### `origMinVar?` Monotonicity Helpers -/

theorem computeSlideChoice_origMinVar_mono (sa : ScopeAnalysis) (origLMin? : Option Expr)
    (stD : LoopFoldState) (rawD : IntervalExpr) (rawLo newMin : Expr) :
    ∀ mv, stD.origMinVar? = some mv →
      (computeSlideChoice sa origLMin? stD rawD rawLo newMin).1.origMinVar? = some mv := by
  intro mv hmv; unfold computeSlideChoice; dsimp only; split <;> simp [hmv]

private theorem computeSlideChoice_maps_eq (sa : ScopeAnalysis) (origLMin? : Option Expr) (stD : LoopFoldState) (rawD : IntervalExpr) (rawLo newMin : Expr) :
    let sc := computeSlideChoice sa origLMin? stD rawD rawLo newMin
    sc.1.rawMap = stD.rawMap ∧ sc.1.reqInL = stD.reqInL ∧ sc.1.curMap = stD.curMap := by
  unfold computeSlideChoice; dsimp only; split <;> cases stD.origMinVar? <;> exact ⟨rfl, rfl, rfl⟩

private theorem slideDimStep_cases (ap : AnalyzedPipeline) (sa : ScopeAnalysis) (origLMin? : Option Expr) (ancOMV : List (LoopRef × Var))
    (f : Func) (bufSym : Var) (rawB : BoxExpr) (allCons isTiled stepTotalOk : Bool) (st : LoopFoldState) (curB : BoxExpr) (rawD : IntervalExpr) (d : Nat) :
    let res := slideDimStep ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk (st, curB) (rawD, d)
    (res.1.rawMap = st.rawMap ∧ res.1.reqInL = st.reqInL ∧ res.1.curMap = st.curMap) ∧
    ((res.2 = curB ∧ res.1.origMinVar? = st.origMinVar?) ∨
     ∃ rawLo rawHi, rawD = ⟨some rawLo, some rawHi⟩ ∧ isTotalArithInterval rawD = true ∧
       intervalAlwaysInt ap sa.ref (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawD = true ∧ stepTotalOk = true ∧
       let sc := computeSlideChoice sa origLMin? st rawD rawLo (Expr.max rawLo (.add (substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi) (.const 1)))
       res.1.origMinVar? = sc.1.origMinVar? ∧ res.2 = curB.set d ⟨some sc.2, some rawHi⟩) := by
  unfold slideDimStep; dsimp only
  cases hBF : findBufFoldList? st.bufFolds bufSym with
  | none => simp
  | some bf =>
    dsimp only; split_ifs with h1 h2 h3 hAll _ h4
    all_goals try exact ⟨⟨rfl, rfl, rfl⟩, .inl ⟨rfl, rfl⟩⟩
    · cases constExtentUpperBound sa.loopVar sa.step rawD <;> exact ⟨⟨rfl, rfl, rfl⟩, .inl ⟨rfl, rfl⟩⟩
    · cases constExtentUpperBound sa.loopVar sa.step rawD <;> exact ⟨⟨rfl, rfl, rfl⟩, .inl ⟨rfl, rfl⟩⟩
    all_goals
      rcases rawD with ⟨_ | rawLo, _ | rawHi⟩ <;> try exact ⟨⟨rfl, rfl, rfl⟩, .inl ⟨rfl, rfl⟩⟩
      dsimp only; split_ifs
      · have hTAI : isTotalArithInterval ⟨some rawLo, some rawHi⟩ = true ∧ intervalAlwaysInt ap sa.ref (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) ⟨some rawLo, some rawHi⟩ = true := by grind
        exact ⟨computeSlideChoice_maps_eq sa origLMin? st _ rawLo _, .inr ⟨rawLo, rawHi, rfl, hTAI.1, hTAI.2, by simp_bool at h4; exact h4.1.1.2, rfl, rfl⟩⟩
      · exact ⟨⟨rfl, rfl, rfl⟩, .inl ⟨rfl, rfl⟩⟩

theorem slideDimStep_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (ancOMV : List (LoopRef × Var)) (f : Func) (bufSym : Var)
    (rawB : BoxExpr) (allCons isTiled stepTotalOk : Bool)
    (acc : LoopFoldState × BoxExpr) (item : IntervalExpr × Nat) :
    ∀ mv, acc.1.origMinVar? = some mv →
      (slideDimStep ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk acc item).1.origMinVar? = some mv := fun mv hmv =>
  (slideDimStep_cases ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk acc.1 acc.2 item.1 item.2).2.elim
    (fun ⟨_, h⟩ => h.trans hmv) (fun ⟨rawLo, _, _, _, _, _, h, _⟩ => h.trans (computeSlideChoice_origMinVar_mono sa origLMin? acc.1 item.1 rawLo _ mv hmv))

private theorem slideOutputDims_maps_eq {ap : AnalyzedPipeline} {sa : ScopeAnalysis} {origLMin? : Option Expr} {ancOMV : List (LoopRef × Var)}
    {f : Func} {bufSym : Var} {rawB : BoxExpr} {allCons isTiled stepTotalOk : Bool} :
    ∀ (items : List (IntervalExpr × Nat)) (acc : LoopFoldState × BoxExpr),
      let out := items.foldl (slideDimStep ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk) acc
      out.1.rawMap = acc.1.rawMap ∧ out.1.reqInL = acc.1.reqInL ∧ out.1.curMap = acc.1.curMap
  | [], _ => ⟨rfl, rfl, rfl⟩
  | x :: rest, acc => let h1 := (slideDimStep_cases ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk acc.1 acc.2 x.1 x.2).1
    let ⟨hA, hB, hC⟩ := slideOutputDims_maps_eq rest _; ⟨hA.trans h1.1, hB.trans h1.2.1, hC.trans h1.2.2⟩

theorem slideOutputDims_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (ancOMV : List (LoopRef × Var)) (f : Func) (bufSym : Var)
    (rawB : BoxExpr) (allCons isTiled stepTotalOk : Bool)
    (items : List (IntervalExpr × Nat)) (acc : LoopFoldState × BoxExpr) :
    ∀ mv, acc.1.origMinVar? = some mv →
      (items.foldl (slideDimStep ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk) acc).1.origMinVar? = some mv := by
  induction items generalizing acc with | nil => exact fun _ h => h | cons x rest ih => exact fun mv h => ih _ mv (slideDimStep_origMinVar_mono ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk acc x mv h)

theorem slideFuncOutputStep_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (crops : List (Var × Nat)) (ancOMV : List (LoopRef × Var))
    (f : Func) (stepTotalOk : Bool) (st : LoopFoldState) (o : FuncOutput) :
    ∀ mv, st.origMinVar? = some mv →
      (slideFuncOutputStep ap sa origLMin? crops ancOMV f stepTotalOk st o).origMinVar? = some mv := by
  intro mv hmv; unfold slideFuncOutputStep; dsimp only; split; · exact hmv
  · split; · exact slideOutputDims_origMinVar_mono ap sa origLMin? ancOMV f o.buffer _ _ _ stepTotalOk _ (st, _) mv hmv
    · exact hmv

theorem slideFuncOutputStep_foldl_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (crops : List (Var × Nat)) (ancOMV : List (LoopRef × Var))
    (f : Func) (stepTotalOk : Bool) (os : List FuncOutput) (st : LoopFoldState) :
    ∀ mv, st.origMinVar? = some mv →
      (os.foldl (slideFuncOutputStep ap sa origLMin? crops ancOMV f stepTotalOk) st).origMinVar? = some mv := by
  induction os generalizing st with | nil => exact fun _ h => h | cons o rest ih => exact fun mv h => ih _ mv (slideFuncOutputStep_origMinVar_mono ap sa origLMin? crops ancOMV f stepTotalOk st o mv h)

theorem slideLoopFunc_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLB : IntervalExpr) (crops : List (Var × Nat))
    (parRaw parCur : List (Var × BoxExpr)) (ancOMV : List (LoopRef × Var))
    (st st' : LoopFoldState) (fid : FuncId)
    (hRun : slideLoopFunc ap sa origLB crops parRaw parCur ancOMV st fid = .ok st') :
    ∀ mv, st.origMinVar? = some mv → st'.origMinVar? = some mv := by
  intro mv hmv; unfold slideLoopFunc at hRun
  cases hF : ap.findSanFunc? fid with | none => simp [hF, bind, Except.bind] at hRun | some sf =>
  simp only [hF] at hRun; peel_monad at hRun; rcases hRun with ⟨_, rfl, _, _, _, _, _, _, hReq2⟩
  split at hReq2
  · rename_i padInp _ _ _ _ _
    cases hfb : ap.spec.findBuffer? padInp.orig.buffer with | none => simp [hfb, bind, Except.bind] at hReq2 | some _ =>
    simp only [hfb] at hReq2; peel_monad at hReq2; rcases hReq2 with ⟨_, rfl, hReq2⟩
    split_ifs at hReq2; · simp [bind, Except.bind] at hReq2
    all_goals peel_monad at hReq2; rcases hReq2 with ⟨_, rfl, rfl⟩; exact slideFuncOutputStep_foldl_origMinVar_mono ap sa origLB.min crops ancOMV sf.orig _ sf.orig.outputs _ mv hmv
  · peel_monad at hReq2; rcases hReq2 with ⟨_, rfl, rfl⟩; exact slideFuncOutputStep_foldl_origMinVar_mono ap sa origLB.min crops ancOMV sf.orig _ sf.orig.outputs _ mv hmv

theorem slideLoopFunc_foldlM_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLB : IntervalExpr) (crops : List (Var × Nat))
    (parRaw parCur : List (Var × BoxExpr)) (ancOMV : List (LoopRef × Var))
    (fids : List FuncId) (st st' : LoopFoldState)
    (hRun : fids.foldlM (slideLoopFunc ap sa origLB crops parRaw parCur ancOMV) st = .ok st') :
    ∀ mv, st.origMinVar? = some mv → st'.origMinVar? = some mv := by
  induction fids generalizing st with
  | nil => simp only [List.foldlM_nil] at hRun; peel_monad at hRun; subst st'; exact fun _ h => h
  | cons fid rest ih =>
    rw [List.foldlM_cons] at hRun; peel_monad at hRun; rcases hRun with ⟨stMid, h1, hRun⟩
    exact fun mv hmv => ih stMid hRun mv (slideLoopFunc_origMinVar_mono ap sa origLB crops parRaw parCur ancOMV st stMid fid h1 mv hmv)

/-- Monotonicity of `slideDimStep` fold over `rawB.zipIdx`: preserves `BoxSafe (fun _ => True)`,
    `isBoundedBox`, and `BoxDimSub` against `reqBox`. -/
theorem slideOutputDims_mono {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLMin? : Option Expr} {ancOMV : List (LoopRef × Var)}
    {f : Func} {bO : BufferExpr} {rawB curB0 : BoxExpr}
    {allCons isTiled stepTotalOk : Bool}
    {stD : LoopFoldState} {finalOmv? : Option Var}
    {fnEnv : PureExprEnv} {curEnv : Env} {reqBox : Var → Box}
    (hStepT : stepTotalOk = true → isTotalArithExpr sa.step = true ∧ exprAlwaysInt ap 0 [] sa.step = true)
    (_hRawSafe : BoxSafe (fun _ => True) rawB) (hRawBnd : isBoundedBox rawB = true)
    (hRawSub : BoxDimSub fnEnv curEnv rawB (reqBox bO.sym))
    (hCurSafe : BoxSafe (fun _ => True) curB0) (hCurBnd : isBoundedBox curB0 = true)
    (hCurSub : BoxDimSub fnEnv curEnv curB0 (reqBox bO.sym))
    (hIntFinal : IntEnvWithOMV ap sa.ref
      (match finalOmv? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) curEnv)
    (hOmvReach : ∀ mv,
      (rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (stD, curB0)).1.origMinVar? = some mv →
      finalOmv? = some mv) :
    let res := rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (stD, curB0)
    BoxSafe (fun _ => True) res.2 ∧
    isBoundedBox res.2 = true ∧
    BoxDimSub fnEnv curEnv res.2 (reqBox bO.sym) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  set finalOMV := match finalOmv? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV
  set stepFn := slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk
  refine foldl_inv_rem (P := fun _ acc => BoxSafe (fun _ => True) acc.2 ∧ isBoundedBox acc.2 = true ∧ BoxDimSub fnEnv curEnv acc.2 (reqBox bO.sym)) rawB.zipIdx (stD, curB0) ⟨hCurSafe, hCurBnd, hCurSub⟩ ?_
  intro done ⟨rawD, d⟩ rem ⟨st, curB⟩ hSplit hAccEq ⟨hCS, hCB, hCSub⟩
  have hGetRawD : rawB[d]? = some rawD := by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (by rw [hSplit]; simp : (rawD, d) ∈ rawB.zipIdx)
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk; rcases hgk with ⟨rfl, rfl⟩; simp [show k < rawB.length by simpa using hk]
  have hOmvToFin : ∀ (s0 : LoopFoldState) (ls : List (IntervalExpr × Nat)) (cb : BoxExpr), rawB.zipIdx.foldl stepFn (stD, curB0) = ls.foldl stepFn (s0, cb) → ∀ mv, s0.origMinVar? = some mv → finalOmv? = some mv :=
    fun s0 ls cb hEq mv hmv => hOmvReach mv (hEq ▸ slideOutputDims_origMinVar_mono ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk ls (s0, cb) mv hmv)
  rcases (slideDimStep_cases ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk st curB rawD d).2 with
    ⟨hCurEq, _⟩ | ⟨rawLo, rawHi, rfl, hTAI, hIAI, hStepOk, hResOmv, hCurEq⟩
  · simpa [stepFn, hCurEq] using ⟨hCS, hCB, hCSub⟩
  · have hOmvSt := hOmvToFin st ((⟨some rawLo, some rawHi⟩, d) :: rem) curB (by rw [hSplit, List.foldl_append, ← hAccEq])
    have hSubSt : ∀ p ∈ (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV), p ∈ finalOMV := fun p hp => by
      cases hO : st.origMinVar? <;> rw [hO] at hp; · cases finalOmv? <;> [exact hp; exact List.mem_cons_of_mem _ hp]
      · rename_i mv; dsimp only [finalOMV]; rw [hOmvSt mv hO]; exact hp
    obtain ⟨hStT, hStAI⟩ := hStepT hStepOk; simp only [isTotalArithInterval, intervalAlwaysInt, Bool.and_eq_true] at hTAI hIAI
    have hLoAI := exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubSt (isTotalArithExpr_noBufField hTAI.1) hIAI.1
    have hHiAI := exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubSt (isTotalArithExpr_noBufField hTAI.2) hIAI.2
    obtain ⟨hPrevT, hPrevAI, _, _⟩ := evalPureInt_prevHi_spec ha hr1 hrLt hStT hStAI hTAI.2 hHiAI; rw [← hLvEq] at hPrevT hPrevAI
    set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi; set newMin := Expr.max rawLo (.add prevHi (.const 1))
    have hAddT : isTotalArithExpr (.add prevHi (.const 1)) = true := by simp [Expr.add, isTotalArithExpr, hPrevT]
    have hNewMinT : isTotalArithExpr newMin = true := by simp [newMin, Expr.max, isTotalArithExpr, hTAI.1, hAddT]
    have hNewMinAI : exprAlwaysInt ap sa.ref finalOMV newMin = true := by
      unfold exprAlwaysInt; rw [Bool.not_eq_true']
      cases hu : exprUsesVarPred (fun v => !isAlwaysIntVar ap sa.ref finalOMV v) newMin with | false => rfl | true =>
      obtain ⟨v, hvP, hvm⟩ := exprUsesVarPred_imp_mentionsVar newMin hu; simp only [newMin, Expr.max, Expr.add, exprMentionsVar, Bool.or_eq_true, Bool.or_false] at hvm
      exact absurd (hvm.elim (exprAlwaysInt_imp (isTotalArithExpr_noBufField hTAI.1) hLoAI) (exprAlwaysInt_imp (isTotalArithExpr_noBufField hPrevT) hPrevAI)) (by simpa using hvP)
    obtain ⟨rLoVal, hEvRLo⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt hIntFinal hTAI.1 hLoAI
    obtain ⟨nmVal, hEvNM⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt hIntFinal hNewMinT hNewMinAI
    obtain ⟨rLo', hRLo', hLeNM⟩ := (evalPureInt_slidLo_ge_rawLo (isTotalArithExpr_isPure hTAI.1) (isTotalArithExpr_isPure hAddT)).1 nmVal hEvNM
    rw [hEvRLo, Except.ok.injEq] at hRLo'; subst rLo'
    set sc := computeSlideChoice sa origLMin? st ⟨some rawLo, some rawHi⟩ rawLo newMin
    have hScOmv : ∀ mv, sc.1.origMinVar? = some mv → finalOmv? = some mv := fun mv hmv =>
      hOmvToFin (stepFn (st, curB) (⟨some rawLo, some rawHi⟩, d)).1 rem (stepFn (st, curB) (⟨some rawLo, some rawHi⟩, d)).2
        (by rw [hSplit, List.foldl_append, List.foldl_cons, ← hAccEq]) mv (hResOmv.trans hmv)
    have ⟨hSlidSafe, sLo, hEvS, hGeS⟩ : ExprSafe (fun _ => True) sc.2 ∧ ∃ sLo, evalPureInt fnEnv curEnv sc.2 = .ok sLo ∧ rLoVal ≤ sLo := by
      dsimp only [sc, computeSlideChoice]
      cases hBndW : origLMin?.bind (fun origMin => if !exprMentionsVar sa.loopVar origMin then findWarmupShift sa.loopVar sa.step origMin st.curShift ⟨some rawLo, some rawHi⟩ else none) with
      | some _ => exact ⟨⟨isTotalArithExpr_isPure hNewMinT, isTotalArithExpr_noBufField hNewMinT, fun _ _ => trivial⟩, nmVal, hEvNM, hLeNM⟩
      | none =>
        set mv : Var := match st.origMinVar? with | some mv => mv | none => ⟨st.nextVarId⟩
        have hFinMv : finalOmv? = some mv := hScOmv mv (by dsimp only [sc, computeSlideChoice]; rw [hBndW]; cases hO : st.origMinVar? <;> simp [mv, hO])
        obtain ⟨mvVal, hEvMv⟩ := hIntFinal.2.2.2 sa.ref mv (by rw [hFinMv]; exact List.mem_cons_self) (LoopNest.Ancestor.refl _)
        obtain ⟨lvVal, hEvLv⟩ := hIntFinal.2.2.1 sa.ref hr1 (LoopNest.Ancestor.refl _); rw [← hLvEq] at hEvLv
        have hEvSel : evalPureInt fnEnv curEnv (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) = .ok (if lvVal ≤ mvVal then rLoVal else nmVal) := by
          have h1 := evalPureInt_select (isTotalArithExpr_isPure hTAI.1) (isTotalArithExpr_isPure hNewMinT)
            (show evalPureInt fnEnv curEnv (.le (.var sa.loopVar) (.var mv)) = .ok (ofBool (decide (lvVal ≤ mvVal))) from evalPureInt_binOp (op := .le) rfl (evalPureInt_var_ok hEvLv) (evalPureInt_var_ok hEvMv))
          rw [hEvRLo, hEvNM] at h1; by_cases hLe : lvVal ≤ mvVal <;> simpa [hLe, ofBool] using h1
        have hSelSafe : ExprSafe (fun _ => True) (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) :=
          ⟨by simp [Expr.le, isPureExpr, isTotalArithExpr_isPure hTAI.1, isTotalArithExpr_isPure hNewMinT],
           by simp [Expr.le, exprHasNoBufField, isTotalArithExpr_noBufField hTAI.1, isTotalArithExpr_noBufField hNewMinT], fun _ _ => trivial⟩
        refine ⟨by cases hO : st.origMinVar? <;> simpa [mv, hO] using hSelSafe, if lvVal ≤ mvVal then rLoVal else nmVal, by cases hO : st.origMinVar? <;> simpa [mv, hO] using hEvSel, by split_ifs <;> omega⟩
    dsimp only [stepFn]; rw [hCurEq]
    exact ⟨boxSafe_set hCS ⟨fun _ h => by simp at h; exact h ▸ hSlidSafe, fun _ h => by simp at h; exact h ▸ ⟨isTotalArithExpr_isPure hTAI.2, isTotalArithExpr_noBufField hTAI.2, fun _ _ => trivial⟩⟩,
      isBoundedBox_set hCB rfl, boxDimSub_set_slidLo_on hRawSub hCSub hRawBnd hGetRawD hEvS fun rLo h => by rw [hEvRLo, Except.ok.injEq] at h; omega⟩

/-! ### Private Map Invariants & Helpers for `slideAndFoldOneLoop` -/

section MonoHelpers
private def BoxMapOk (spec : PipelineSpec) (fnEnv : PureExprEnv) (env : Env) (reqBox : Var → Box) (m : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ spec.buffers, ∃ bx, getBoxAssoc m b.sym = some bx ∧ bx.length = b.dims.length ∧
    BoxSafe (fun _ => True) bx ∧ (b.sym ∉ spec.inputs → isBoundedBox bx = true) ∧ (b.constant.isNone = true → BoxDimSub fnEnv env bx (reqBox b.sym))
private def ReqMapOk (spec : PipelineSpec) (fnEnv : PureExprEnv) (env : Env) (rq : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ spec.buffers, ∀ rqB, getBoxAssoc rq b.sym = some rqB →
    rqB.length = b.dims.length ∧ BoxSafe (fun _ => True) rqB ∧ isBoundedBox rqB = true ∧ BoxEvalOk fnEnv env rqB
private theorem buf_eq_of_sym {spec : PipelineSpec} (hnd : (spec.buffers.map (·.sym)).Nodup)
    {b₁ b₂ : BufferExpr} (h1 : b₁ ∈ spec.buffers) (h2 : b₂ ∈ spec.buffers) (heq : b₁.sym = b₂.sym) : b₁ = b₂ :=
  Option.some.inj (((findBuffer?_eq_some_iff hnd).mpr ⟨h1, heq⟩).symm.trans ((findBuffer?_eq_some_iff hnd).mpr ⟨h2, rfl⟩))
private theorem not_in_of_out {spec : PipelineSpec} {res : ResolvedSchedule} (hv : ResolvedValid spec res)
    {f : Func} {o : FuncOutput} {b : BufferExpr} (hf : f ∈ spec.funcs) (ho : o ∈ f.outputs) (hs : b.sym = o.buffer) : b.sym ∉ spec.inputs :=
  fun hi => let ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi; hNoP f hf o ho hs.symm
private theorem not_const_of_out {spec : PipelineSpec} {res : ResolvedSchedule} (hv : ResolvedValid spec res)
    {f : Func} {o : FuncOutput} {b : BufferExpr} (hb : b ∈ spec.buffers) (hf : f ∈ spec.funcs) (ho : o ∈ f.outputs) (hs : b.sym = o.buffer) : b.constant.isNone = true := by
  cases hc : b.constant with | none => rfl | some _ => exact absurd hs.symm ((hv.buffers_disjoint_args_lets b hb).2.2 (by simp [hc]) f hf o ho)
private theorem boxMapOk_set {spec : PipelineSpec} (hnd : (spec.buffers.map (·.sym)).Nodup)
    {fnEnv : PureExprEnv} {env : Env} {reqBox : Var → Box} {m : List (Var × BoxExpr)} {b0 : BufferExpr} {bx : BoxExpr}
    (hOk : BoxMapOk spec fnEnv env reqBox m) (hb0 : b0 ∈ spec.buffers) (hLen : bx.length = b0.dims.length)
    (hSafe : BoxSafe (fun _ => True) bx) (hBnd : b0.sym ∉ spec.inputs → isBoundedBox bx = true) (hSub : b0.constant.isNone = true → BoxDimSub fnEnv env bx (reqBox b0.sym)) :
    BoxMapOk spec fnEnv env reqBox (setBoxAssoc m b0.sym bx) := fun b hb => by
  by_cases h : b.sym = b0.sym; · obtain rfl := buf_eq_of_sym hnd hb hb0 h; exact ⟨bx, getBoxAssoc_set_self .., hLen, hSafe, hBnd, hSub⟩
  · rw [getBoxAssoc_set_ne _ _ h]; exact hOk b hb
private theorem reqMapOk_union {spec : PipelineSpec} (hnd : (spec.buffers.map (·.sym)).Nodup)
    {fnEnv : PureExprEnv} {env : Env} {rq : List (Var × BoxExpr)} {inBuf : BufferExpr} {addB : BoxExpr}
    (hIn : inBuf ∈ spec.buffers) (hRq : ReqMapOk spec fnEnv env rq) (hLen : addB.length = inBuf.dims.length)
    (hSafe : BoxSafe (fun _ => True) addB) (hBnd : isBoundedBox addB = true) (hEv : BoxEvalOk fnEnv env addB) :
    ReqMapOk spec fnEnv env (unionBoxAssoc rq inBuf.sym addB) := fun b hb rqB hget => by
  by_cases h : b.sym = inBuf.sym
  · obtain rfl := buf_eq_of_sym hnd hb hIn h; rw [getBoxAssoc_union_self] at hget
    cases hPrev : getBoxAssoc rq b.sym with
    | none => simp only [hPrev, Option.some.injEq] at hget; subst rqB; exact ⟨hLen, hSafe, hBnd, hEv⟩
    | some prev =>
      simp only [hPrev, Option.some.injEq] at hget; subst rqB; obtain ⟨hPL, hPS, hPB, hPE⟩ := hRq b hb prev hPrev
      exact ⟨by rw [boxUnion_length, hPL, hLen, Nat.max_self], boxUnion_safe hPS hSafe, isBoundedBox_boxUnion hPB hBnd, boxEvalOk_boxUnion (hPL.trans hLen.symm) hPS hSafe hPE hEv⟩
  · rw [getBoxAssoc_union_ne _ _ h] at hget; exact hRq b hb rqB hget
private theorem len_bnd_of_not_bad {bx : BoxExpr} {n : Nat} (h : ¬(bx.length != n || !isBoundedBox bx) = true) :
    bx.length = n ∧ isBoundedBox bx = true := by cases h1 : (bx.length != n) <;> cases h2 : isBoundedBox bx <;> simp_all
private theorem len_bnd2_of_not_bad {rB cB : BoxExpr} {n : Nat} (h : ¬(rB.length != n || !isBoundedBox rB || cB.length != n || !isBoundedBox cB) = true) :
    rB.length = n ∧ isBoundedBox rB = true ∧ cB.length = n ∧ isBoundedBox cB = true := by
  cases h1 : (rB.length != n) <;> cases h2 : isBoundedBox rB <;> cases h3 : (cB.length != n) <;> cases h4 : isBoundedBox cB <;> simp_all
end MonoHelpers

/-- Single-loop `loopBounds` evaluation under `parEnv` whenever parent `parCur` bounds satisfy `BoxDimSub`. -/
theorem slideAndFoldOneLoop_loopBounds_eval {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    {parRaw parCur : List (Var × BoxExpr)} {ancOMV : List (LoopRef × Var)}
    {bfs0 bfs1 : List BufferFoldInfo} {nxt0 nxt1 : Nat} {sfi : ScopeFoldInfo}
    {fnEnv : PureExprEnv} {parEnv : Env} {reqBox : Var → Box}
    (hParComplete : ∀ b ∈ spec.buffers, ∃ pCur, getBoxAssoc parCur b.sym = some pCur ∧
      pCur.length = b.dims.length ∧ BoxSafe (fun _ => True) pCur ∧
      (b.sym ∉ spec.inputs → isBoundedBox pCur = true))
    (hParSubCur : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc parCur b.sym = some box → BoxDimSub fnEnv parEnv box (reqBox b.sym))
    (hRun : slideAndFoldOneLoop ap sa parRaw parCur ancOMV bfs0 nxt0 = .ok (sfi, bfs1, nxt1)) :
    ∃ lo hi : Int, evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lo, some hi) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  obtain ⟨hCropsNe, _, hCropsValid⟩ := hv.loopCrops_valid sa.ref hr1 hrLt
  unfold slideAndFoldOneLoop at hRun; peel_monad at hRun; rcases hRun with ⟨lBounds?, hFoldLB, hRun⟩
  cases lBounds? with | none => simp [bind, Except.bind] at hRun | some lb =>
  peel_monad at hRun; rcases hRun with ⟨_, rfl, _, _, _, _, st1, _, rfl, _, _⟩
  have hPE := foldlM_except_inv (P := fun done acc? => (done = [] → acc? = none) ∧
      (done ≠ [] → ∃ acc lo hi, acc? = some acc ∧ IntervalSafe (fun _ => True) acc ∧ evalPureInterval fnEnv parEnv acc = .ok (some lo, some hi)))
    (ap.resolved.loopCrops sa.ref) none (some lb) ⟨fun _ => rfl, fun h => absurd rfl h⟩ (fun done ⟨buf, dim⟩ rem acc? acc?' hSplit ⟨hNil, hNe⟩ hStep => by
      obtain ⟨fP, b, hProd, hfb, hdLt, _⟩ := hCropsValid buf dim (by rw [hSplit]; simp)
      have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      simp only [bind, Except.bind] at hStep
      cases hpb : getBoxAssoc parCur buf with | none => simp [hpb] at hStep | some pb =>
      cases hpiv : pb[dim]? with | none => simp [hpb, hpiv] at hStep | some piv =>
      cases hBnd : isBoundedInterval piv with | false => simp [hpb, hpiv, hBnd] at hStep | true =>
      simp only [hpb, hpiv, hBnd, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst acc?'
      obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hParComplete b hbMem.1
      have hpbB : getBoxAssoc parCur b.sym = some pb := hbMem.2 ▸ hpb; rw [hpbB, Option.some.injEq] at hpb'; subst pb'
      have hSubPb := hParSubCur b hbMem.1 (not_const_of_out hv hbMem.1 hfP hoP (hbMem.2.trans hoEq.symm)) pb hpbB
      obtain ⟨pLo, pHi, hEvPiv, _⟩ := boxDimSub_bounded_eval (hPbBnd (not_in_of_out hv hfP hoP (hbMem.2.trans hoEq.symm)))
        hSubPb dim piv ((reqBox b.sym)[dim]'(by rw [← hSubPb.1, hPbLen]; exact hdLt)) hpiv (List.getElem?_eq_getElem _)
      refine ⟨by simp, fun _ => ?_⟩
      cases hAcc : acc? with
      | none => exact ⟨piv, pLo, pHi, rfl, hPbSafe piv (List.mem_of_getElem? hpiv), hEvPiv⟩
      | some acc =>
        obtain ⟨acc0, _, _, hAcc0, hAccS, hEvA⟩ := hNe (fun h => by simp [hNil h] at hAcc); rw [hAcc, Option.some.injEq] at hAcc0; subst acc0
        obtain ⟨loU, hiU, hEvU⟩ := evalPureInterval_emptyAwareUnion_ok hAccS (hPbSafe piv (List.mem_of_getElem? hpiv)) hEvA hEvPiv
        exact ⟨_, loU, hiU, rfl, intervalSafe_emptyAwareIntervalUnion hAccS (hPbSafe piv (List.mem_of_getElem? hpiv)), hEvU⟩) hFoldLB
  obtain ⟨lb0, oLo, oHi, hEq, _, hEvO⟩ := hPE.2 hCropsNe; rw [Option.some.injEq] at hEq; subst lb0; dsimp only
  split
  · rcases lb with ⟨_ | loE, hi?⟩
    · obtain ⟨hL, _⟩ := (evalPureInterval_iff ..).mp hEvO; simp [OptEndpointEval] at hL
    · obtain ⟨hL, hH⟩ := (evalPureInterval_iff ..).mp hEvO
      exact ⟨oLo - st1.curShift, oHi, (evalPureInterval_iff ..).mpr ⟨evalPureInt_binOp (op := .sub) rfl hL (evalPureInt_const ..), hH⟩⟩
  · exact ⟨oLo, oHi, hEvO⟩

section MonoLoopCtx
variable {ap : AnalyzedPipeline} {sa : ScopeAnalysis} {parRaw parCur : List (Var × BoxExpr)} {ancOMV : List (LoopRef × Var)}
  {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box} {finalOmv? : Option Var}
  (ha : AnalyzedValid ap.spec ap) (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < ap.spec.loops.size) (hFindSa : ap.findScope? sa.ref = some sa)
  (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
  (hAgree0 : ∀ v, OkVarAtScope ap.spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
  (hReq : ReqBoxValid fnEnv ap.spec rootEnv reqBox) (hStepEval : ∃ sVal : Int, evalPureInt fnEnv sanEnv sa.step = .ok sVal)

include ha hr1 hrLt hFindSa hAgree0 hStepEval in
private theorem initCrop_mono {omvs : List (LoopRef × Var)} {base out : List (Var × BoxExpr)} {e1 e2 : Var × Nat → BuildError}
    (hIntCur : IntEnvWithOMV ap sa.ref omvs curEnv) (hBase : BoxMapOk ap.spec fnEnv curEnv reqBox base)
    (hIC : (ap.resolved.loopCrops sa.ref).foldlM (m := Except BuildError) (fun cb p => match getBoxAssoc cb p.1 with
      | some pb => match pb[p.2]? with | some piv => .ok (setBoxAssoc cb p.1 (pb.set p.2 (IntervalExpr.intersect piv ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩))) | none => .error (e2 p)
      | none => .error (e1 p)) base = .ok out) : BoxMapOk ap.spec fnEnv curEnv reqBox out := by
  have hv := ha.resolved_valid; obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hFindSa
  obtain ⟨lvVal, hLv⟩ := hIntCur.2.2.1 sa.ref hr1 (LoopNest.Ancestor.refl _); rw [← hsv.loopVar_eq] at hLv; obtain ⟨sVal, hStepSan⟩ := hStepEval
  have hStepCur : evalPureInt fnEnv curEnv sa.step = .ok sVal := (evalPureInt_agreeOn fnEnv sa.step fun v hvm => hAgree0 v (hsv.step_safe.2.2 v hvm)).trans hStepSan
  set tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
  have hTileSafe : IntervalSafe (fun _ => True) tile := ⟨fun _ h => by simp [tile] at h; subst h; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
    fun _ h => by simp [tile] at h; subst h; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hsv.step_safe.1], by simp [Expr.sub, Expr.add, exprHasNoBufField, hsv.step_safe.2.1], fun _ _ => trivial⟩⟩
  have hTileEval : evalPureInterval fnEnv curEnv tile = .ok (some lvVal, some (lvVal + sVal - 1)) :=
    (evalPureInterval_iff ..).mpr ⟨evalPureInt_var_ok hLv, evalPureInt_binOp (op := .sub) rfl (evalPureInt_binOp (op := .add) hsv.step_safe.1 (evalPureInt_var_ok hLv) hStepCur) (evalPureInt_const ..)⟩
  refine foldlM_except_inv (P := fun _ cb => BoxMapOk ap.spec fnEnv curEnv reqBox cb) (ap.resolved.loopCrops sa.ref) base out hBase ?_ hIC
  intro done ⟨buf, dim⟩ rem cbA cbB hSplit hA hStep
  obtain ⟨fP, bP, hProdP, hfbP, hdLt, _⟩ := (hv.loopCrops_valid sa.ref hr1 hrLt).2.2 buf dim (by rw [hSplit]; simp)
  have hbP := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP; obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP
  have hNotInP := not_in_of_out hv hfP hoP (hbP.2.trans hoEq.symm)
  cases hpb : getBoxAssoc cbA buf with | none => simp [hpb] at hStep | some pb =>
  cases hpiv : pb[dim]? with | none => simp [hpb, hpiv] at hStep | some piv =>
  simp only [hpb, hpiv, Except.ok.injEq] at hStep; subst cbB
  obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd, hPbSub⟩ := hA bP hbP.1; rw [hbP.2, hpb, Option.some.injEq] at hpb'; subst pb'; rw [← hbP.2]
  refine boxMapOk_set hv.buf_syms_nodup hA hbP.1 (by simp [hPbLen]) (boxSafe_set hPbSafe (intervalSafe_intersect (hPbSafe piv (List.mem_of_getElem? hpiv)) hTileSafe))
    (fun _ => isBoundedBox_set (hPbBnd hNotInP) (isBoundedInterval_intersect (List.all_eq_true.mp (hPbBnd hNotInP) piv (List.mem_of_getElem? hpiv)) rfl)) fun hnc => ?_
  have hSubPb := hPbSub hnc; refine ⟨by simp [hSubPb.1], fun d' siv civ hsiv hciv => ?_⟩
  by_cases hdEq : d' = dim
  · subst hdEq; rw [List.getElem?_set_self (by omega), Option.some.injEq] at hsiv; subst siv
    obtain ⟨_, _, hEvPiv, hSubPiv⟩ := boxDimSub_bounded_eval (hPbBnd hNotInP) hSubPb d' piv civ hpiv hciv
    exact ⟨_, evalPureInterval_intersect hTileSafe hEvPiv hTileEval, optIntervalSubset_trans (optIntervalIntersect_subset_left ..) hSubPiv⟩
  · rw [List.getElem?_set_ne (Ne.symm hdEq)] at hsiv; exact hSubPb.2 d' siv civ hsiv hciv

include ha hr1 hrLt hFindSa hReq in
private theorem step2_mono {sf : SanitizedFunc} (hfMem : sf.orig ∈ ap.spec.funcs) {origLMin? : Option Expr} {st1Mid : LoopFoldState}
    (hIntCur : IntEnvWithOMV ap sa.ref (match finalOmv? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) curEnv)
    (hROk : BoxMapOk ap.spec fnEnv curEnv reqBox st1Mid.rawMap) (hCOk : BoxMapOk ap.spec fnEnv curEnv reqBox st1Mid.curMap)
    (hSt2Omv : ∀ mv, (sf.orig.outputs.foldl (slideFuncOutputStep ap sa origLMin? (ap.resolved.loopCrops sa.ref) ancOMV sf.orig
        (isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step)) st1Mid).origMinVar? = some mv → finalOmv? = some mv) :
    let st2 := sf.orig.outputs.foldl (slideFuncOutputStep ap sa origLMin? (ap.resolved.loopCrops sa.ref) ancOMV sf.orig
      (isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step)) st1Mid
    st2.rawMap = st1Mid.rawMap ∧ st2.reqInL = st1Mid.reqInL ∧ BoxMapOk ap.spec fnEnv curEnv reqBox st2.rawMap ∧ BoxMapOk ap.spec fnEnv curEnv reqBox st2.curMap := by
  have hv := ha.resolved_valid; obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hFindSa
  set stepT := isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step
  refine foldl_inv_rem (P := fun _ stD => stD.rawMap = st1Mid.rawMap ∧ stD.reqInL = st1Mid.reqInL ∧
      BoxMapOk ap.spec fnEnv curEnv reqBox stD.rawMap ∧ BoxMapOk ap.spec fnEnv curEnv reqBox stD.curMap) sf.orig.outputs st1Mid ⟨rfl, rfl, hROk, hCOk⟩ ?_
  intro doneO o remO stD hSplitO hStDEq ⟨hRawD, hReqD, hRD, hCD⟩
  have hoMem : o ∈ sf.orig.outputs := by rw [hSplitO]; simp
  unfold slideFuncOutputStep; dsimp only
  by_cases hCand : isSlideFoldCandidate ap sa.ref stD.bufFolds o.buffer = true
  · simp only [hCand, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    cases hGR : getBoxAssoc stD.rawMap o.buffer with | none => exact ⟨hRawD, hReqD, hRD, hCD⟩ | some rawB =>
    cases hGC : getBoxAssoc stD.curMap o.buffer with | none => exact ⟨hRawD, hReqD, hRD, hCD⟩ | some curB0 =>
    dsimp only; obtain ⟨bO, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
    have hbO := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
    have hNotInBO := not_in_of_out hv hfMem hoMem hbO.2; have hNotConstBO := not_const_of_out hv hbO.1 hfMem hoMem hbO.2
    obtain ⟨rB', hR', _, hRS', hRB', hRSub⟩ := hRD bO hbO.1; rw [hbO.2, hGR, Option.some.injEq] at hR'; subst rB'
    obtain ⟨cB', hC', _, hCS', hCB', hCSub⟩ := hCD bO hbO.1; rw [hbO.2, hGC, Option.some.injEq] at hC'; subst cB'
    have hResOmv : ∀ mv, (rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV sf.orig bO.sym rawB
        (allConsumersInLoop ap sa.ref bO.sym) ((ap.resolved.loopCrops sa.ref).any (fun p => p.1 == bO.sym)) stepT) (stD, curB0)).1.origMinVar? = some mv → finalOmv? = some mv := fun mv hmv => by
      apply hSt2Omv mv; rw [hSplitO, List.foldl_append, List.foldl_cons, ← hStDEq]
      apply slideFuncOutputStep_foldl_origMinVar_mono ap sa origLMin? (ap.resolved.loopCrops sa.ref) ancOMV sf.orig stepT remO
      unfold slideFuncOutputStep; dsimp only; simp only [hCand, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGR, hGC]; simpa only [hbO.2] using hmv
    have hDims := slideOutputDims_mono ha hr1 hrLt hsv.loopVar_eq (f := sf.orig) (bO := bO) (allCons := allConsumersInLoop ap sa.ref bO.sym)
      (isTiled := (ap.resolved.loopCrops sa.ref).any (fun p => p.1 == bO.sym)) (stepTotalOk := stepT) (stD := stD) (finalOmv? := finalOmv?)
      (fun h => (Bool.and_eq_true ..).mp h) hRS' (hRB' hNotInBO) (hRSub hNotConstBO) hCS' (hCB' hNotInBO) (hCSub hNotConstBO) hIntCur hResOmv
    set resD := rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV sf.orig o.buffer rawB
      (allConsumersInLoop ap sa.ref o.buffer) ((ap.resolved.loopCrops sa.ref).any (fun p => p.1 == o.buffer)) stepT) (stD, curB0)
    have ⟨hResRaw, hResReq, hResCur⟩ : resD.1.rawMap = stD.rawMap ∧ resD.1.reqInL = stD.reqInL ∧ resD.1.curMap = stD.curMap := slideOutputDims_maps_eq rawB.zipIdx (stD, curB0)
    rw [hbO.2] at hDims
    refine ⟨hResRaw.trans hRawD, hResReq.trans hReqD, hResRaw ▸ hRD, ?_⟩
    rw [hResCur, ← hbO.2]
    exact boxMapOk_set hv.buf_syms_nodup hCD hbO.1 (by rw [hDims.2.2.1, ← hbO.2, hReq.ranks bO hbO.1]) hDims.1 (fun _ => hDims.2.1) (fun _ => hbO.2 ▸ hDims.2.2)
  · simp only [Bool.eq_false_iff.mpr hCand, Bool.not_false, ↓reduceIte]; exact ⟨hRawD, hReqD, hRD, hCD⟩

include ha hr1 hrLt hFindSa hSound hAgree0 hReq in
private theorem slideLoopFunc_mono (hIntCur : IntEnvWithOMV ap sa.ref (match finalOmv? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) curEnv)
    (hParRaw : BoxMapOk ap.spec fnEnv curEnv reqBox parRaw) (hParCur : BoxMapOk ap.spec fnEnv curEnv reqBox parCur)
    {origLB : IntervalExpr} {stA stB : LoopFoldState} {fid : FuncId}
    (hOmvA : ∀ mv, stA.origMinVar? = some mv → finalOmv? = some mv) (hOmvB : ∀ mv, stB.origMinVar? = some mv → finalOmv? = some mv)
    (hRA : BoxMapOk ap.spec fnEnv curEnv reqBox stA.rawMap) (hCA : BoxMapOk ap.spec fnEnv curEnv reqBox stA.curMap) (hRqA : ReqMapOk ap.spec fnEnv curEnv stA.reqInL)
    (hStep : slideLoopFunc ap sa origLB (ap.resolved.loopCrops sa.ref) parRaw parCur ancOMV stA fid = .ok stB) :
    BoxMapOk ap.spec fnEnv curEnv reqBox stB.rawMap ∧ BoxMapOk ap.spec fnEnv curEnv reqBox stB.curMap ∧ ReqMapOk ap.spec fnEnv curEnv stB.reqInL := by
  have hv := ha.resolved_valid; unfold slideLoopFunc at hStep
  cases hF : ap.findSanFunc? fid with | none => simp [hF, bind, Except.bind] at hStep | some sf =>
  simp only [hF] at hStep; peel_monad at hStep; rcases hStep with ⟨_, rfl, rawCur1, hStep1, outBoxes, hOutBoxes, reqInL1, hReqIn1, hReqIn2⟩
  have hsfMem : sf ∈ ap.sanFuncs := List.mem_of_find?_eq_some hF; have hfMem : sf.orig ∈ ap.spec.funcs := (ha.sanFuncs_props sf hsfMem).orig_mem
  have hIntA : IntEnvWithOMV ap sa.ref (match stA.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) curEnv :=
    intEnvWithOMV_of_mem_sub (fun _ hp => by cases ho : stA.origMinVar? with | none => rw [ho] at hp; cases finalOmv? <;> [exact hp; exact List.mem_cons_of_mem _ hp] | some mv => rw [ho] at hp; rw [hOmvA mv ho]; exact hp) hIntCur
  have hP1 := foldlM_except_inv (P := fun _ (p : List (Var × BoxExpr) × List (Var × BoxExpr)) => BoxMapOk ap.spec fnEnv curEnv reqBox p.1 ∧ BoxMapOk ap.spec fnEnv curEnv reqBox p.2)
    sf.orig.outputs (stA.rawMap, stA.curMap) rawCur1 ⟨hRA, hCA⟩ (fun doneO o remO ⟨rmA, cmA⟩ ⟨rmB, cmB⟩ hSplitO ⟨hR1, hC1⟩ hStO => by
      have hoMem : o ∈ sf.orig.outputs := by rw [hSplitO]; simp
      by_cases hSkip : (decide (o.buffer ∈ ap.spec.outputs) || (ap.resolved.loopCrops sa.ref).any (fun p => p.1 == o.buffer)) = true
      · simp only [hSkip, ↓reduceIte] at hStO; peel_monad at hStO; obtain ⟨rfl, rfl⟩ := hStO; exact ⟨hR1, hC1⟩
      · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hStO
        cases hfb : ap.spec.findBuffer? o.buffer with | none => simp [hfb, bind, Except.bind] at hStO | some bExpr =>
        cases hpR : getBoxAssoc parRaw o.buffer with | none => simp [hfb, hpR, bind, Except.bind] at hStO | some pRaw =>
        cases hpC : getBoxAssoc parCur o.buffer with | none => simp [hfb, hpR, hpC, bind, Except.bind] at hStO | some pCur =>
        simp only [hfb, hpR, hpC] at hStO; peel_monad at hStO; rcases hStO with ⟨_, rfl, _, rfl, _, rfl, hStO⟩
        have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        have hNotInB := not_in_of_out hv hfMem hoMem hbMem.2; have hNotConstB := not_const_of_out hv hbMem.1 hfMem hoMem hbMem.2
        obtain ⟨pR', hpR2, hPRL, hPRS, hPRBnd, hPRSub⟩ := hParRaw bExpr hbMem.1; rw [hbMem.2, hpR, Option.some.injEq] at hpR2; subst pR'
        obtain ⟨pC', hpC2, _, hPCS, _, hPCSub⟩ := hParCur bExpr hbMem.1; rw [hbMem.2, hpC, Option.some.injEq] at hpC2; subst pC'
        set rawBox : BoxExpr := match getBoxAssoc stA.reqInL o.buffer with
          | some rb => if isSlideFoldCandidate ap sa.ref stA.bufFolds o.buffer then stripAndIntersectReq ap sa.ref (match stA.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rb pRaw else boxIntersect rb pRaw
          | none => List.replicate bExpr.dims.length emptyIntervalExpr
        set curBox : BoxExpr := match findBufFoldList? stA.bufFolds o.buffer with | some bf => if bf.slideInfo?.isSome then boxIntersect rawBox pCur else rawBox | none => rawBox
        have hStO' : (if (rawBox.length != bExpr.dims.length || !isBoundedBox rawBox || curBox.length != bExpr.dims.length || !isBoundedBox curBox) = true
            then Except.error (BuildError.unsupportedFeature s!"unbounded internal buffer {o.buffer.id} inside loop {sa.ref}") else Except.ok (setBoxAssoc rmA o.buffer rawBox, setBoxAssoc cmA o.buffer curBox)) = .ok (rmB, cmB) := hStO
        by_cases hBad : (rawBox.length != bExpr.dims.length || !isBoundedBox rawBox || curBox.length != bExpr.dims.length || !isBoundedBox curBox) = true
        · simp [hBad] at hStO'
        · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStO'; obtain ⟨rfl, rfl⟩ := hStO'
          obtain ⟨hRawLen, hRawBnd, hCurLen, hCurBnd⟩ := len_bnd2_of_not_bad hBad
          have ⟨hRawSafe, hRawSub⟩ : BoxSafe (fun _ => True) rawBox ∧ BoxDimSub fnEnv curEnv rawBox (reqBox bExpr.sym) := by
            dsimp only [rawBox]; cases hrq : getBoxAssoc stA.reqInL o.buffer with
            | none => exact ⟨boxSafe_replicate_empty _, hReq.ranks bExpr hbMem.1 ▸ boxDimSub_emptyReplicate fnEnv curEnv (reqBox bExpr.sym)⟩
            | some rb =>
              obtain ⟨hRbL, hRbS, _, hRbEv⟩ := hRqA bExpr hbMem.1 rb (hbMem.2 ▸ hrq); split_ifs
              · exact ⟨stripAndIntersectReq_safe hRbS hPRS, boxDimSub_stripAndIntersectReq ha hrLt hIntA (hRbL.trans hPRL.symm) hPRS (hPRBnd hNotInB) hRbEv (hPRSub hNotConstB)⟩
              · exact ⟨boxIntersect_safe hRbS hPRS, boxDimSub_boxIntersect_right (hRbL.trans hPRL.symm) hPRS (hPRBnd hNotInB) hRbEv (hPRSub hNotConstB)⟩
          have ⟨hCurSafe, hCurSub⟩ : BoxSafe (fun _ => True) curBox ∧ BoxDimSub fnEnv curEnv curBox (reqBox bExpr.sym) := by
            dsimp only [curBox]
            cases findBufFoldList? stA.bufFolds o.buffer with
            | none => exact ⟨hRawSafe, hRawSub⟩
            | some bf => dsimp only; split_ifs; · exact ⟨boxIntersect_safe hRawSafe hPCS, boxDimSub_boxIntersect hPCS hRawSub (hPCSub hNotConstB)⟩
                         · exact ⟨hRawSafe, hRawSub⟩
          rw [← hbMem.2]
          exact ⟨boxMapOk_set hv.buf_syms_nodup hR1 hbMem.1 hRawLen hRawSafe (fun _ => hRawBnd) (fun _ => hRawSub),
            boxMapOk_set hv.buf_syms_nodup hC1 hbMem.1 hCurLen hCurSafe (fun _ => hCurBnd) (fun _ => hCurSub)⟩) hStep1
  set st2 := sf.orig.outputs.foldl (slideFuncOutputStep ap sa origLB.min (ap.resolved.loopCrops sa.ref) ancOMV sf.orig (isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step)) { stA with rawMap := rawCur1.1, curMap := rawCur1.2 }
  have hSt2Omv : ∀ mv, st2.origMinVar? = some mv → finalOmv? = some mv := fun mv hm => by
    apply hOmvB mv; have h2 := hReqIn2; split at h2
    · rename_i _ _ padInp _ _ _
      cases hfbP : ap.spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP, bind, Except.bind] at h2 | some _ =>
      simp only [hfbP] at h2; peel_monad at h2; rcases h2 with ⟨_, rfl, h2⟩; split_ifs at h2; · simp [bind, Except.bind] at h2
      all_goals peel_monad at h2; rcases h2 with ⟨_, rfl, rfl⟩; exact hm
    · peel_monad at h2; rcases h2 with ⟨_, rfl, rfl⟩; exact hm
  obtain ⟨_, hSt2Req, hR2, hC2⟩ := step2_mono ha hr1 hrLt hFindSa hReq hfMem hIntCur hP1.1 hP1.2 hSt2Omv
  obtain ⟨hLenOB, hMapOB⟩ := list_mapM_except_ok_iff.mp hOutBoxes
  have hOBProps : ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr), sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
      BoxSafe (fun _ => True) ob ∧ isBoundedBox ob = true ∧ BoxDimSub fnEnv curEnv ob (reqBox o.buffer) := fun j o ob hgo hgob => by
    have hM := hMapOB j o ob hgo hgob; cases hget : getBoxAssoc st2.curMap o.buffer with | none => simp [hget] at hM | some ob' =>
    simp only [hget, Except.ok.injEq] at hM; subst ob'; have hoMem := List.mem_of_getElem? hgo
    obtain ⟨bO, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem; have hbO := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
    obtain ⟨cB, hC, _, hCS', hCB', hCSub⟩ := hC2 bO hbO.1; rw [hbO.2, hget, Option.some.injEq] at hC; subst cB
    exact ⟨hCS', hCB' (not_in_of_out hv hfMem hoMem hbO.2), hbO.2 ▸ hCSub (not_const_of_out hv hbO.1 hfMem hoMem hbO.2)⟩
  have hP3a := foldlM_except_inv (P := fun _ rq => ReqMapOk ap.spec fnEnv curEnv rq) sf.inputs st2.reqInL reqInL1 (hSt2Req.symm ▸ hRqA)
    (fun doneI sinp remI rqA rqB hSplitI hOkA hStI => by
      have hsinpMem : sinp ∈ sf.inputs := by rw [hSplitI]; simp
      cases hfb : ap.spec.findBuffer? sinp.orig.buffer with | none => simp [hfb, bind, Except.bind] at hStI | some inBuf =>
      simp only [hfb] at hStI; peel_monad at hStI; rcases hStI with ⟨_, rfl, hStI⟩; have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      by_cases hInt : (!(inBuf.sym ∈ ap.spec.inputs) && inBuf.constant.isNone) = true
      · simp only [hInt, ↓reduceIte] at hStI; set rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
        by_cases hBad : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true
        · simp [rawIn, hBad] at hStI
        · simp only [rawIn, hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStI; subst rqB; obtain ⟨hRLen, hRBnd⟩ := len_bnd_of_not_bad hBad
          obtain ⟨_, hICSafe, hBSafe⟩ := sanFunc_input_safe (analyzedValid_sanFuncsReady ha) hsfMem hsinpMem
          have hSubIn := computeInputBounds_dimSub_reqBox hv (analyzedValid_sanFuncsReady ha) (analyzedValid_sanFuncsEvalEq ha hSound) ha.san_ext ha.san_init hSound hAgree0 hReq hsfMem hLenOB hOBProps hsinpMem
          exact reqMapOk_union hv.buf_syms_nodup hInMem.1 hOkA hRLen
            (computeInputBounds_safe (fun ob hob => let ⟨j, hj, hgj⟩ := List.getElem_of_mem hob; (hOBProps j (sf.orig.outputs[j]'(by omega)) ob (List.getElem?_eq_getElem _) (by rw [List.getElem?_eq_getElem hj, hgj])).1)
              (fun iv hiv => let ⟨a, c⟩ := hBSafe iv hiv; ⟨fun e he => ⟨(a e he).1, (a e he).2.1, fun _ _ _ => trivial⟩, fun e he => ⟨(c e he).1, (c e he).2.1, fun _ _ _ => trivial⟩⟩) (boxSafe_true_of_okVar hICSafe))
            hRBnd (boxEvalOk_of_boxDimSub hRBnd ⟨by rw [hRLen, hReq.ranks inBuf hInMem.1], fun d siv civ hsiv hciv => hSubIn d siv civ hsiv (hInMem.2.symm ▸ hciv)⟩)
      · simp only [hInt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStI; subst rqB; exact hOkA) hReqIn1
  split at hReqIn2
  · rename_i _ _ padInp ob _ _
    cases hfbP : ap.spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP, bind, Except.bind] at hReqIn2 | some padBuf =>
    simp only [hfbP] at hReqIn2; peel_monad at hReqIn2; rcases hReqIn2 with ⟨_, rfl, hReqIn2⟩; have hPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
    by_cases hIntP : (!(padBuf.sym ∈ ap.spec.inputs) && padBuf.constant.isNone) = true
    · simp only [hIntP, ↓reduceIte] at hReqIn2
      split at hReqIn2; · simp [bind, Except.bind] at hReqIn2
      · rename_i hBadP; peel_monad at hReqIn2; rcases hReqIn2 with ⟨_, rfl, rfl⟩; obtain ⟨hPLen, hPBnd'⟩ := len_bnd_of_not_bad hBadP
        cases hOuts : sf.orig.outputs with | nil => rw [hOuts] at hLenOB; simp at hLenOB | cons o0 _ =>
        obtain ⟨hObSafe, hObBnd, hObSub⟩ := hOBProps 0 o0 ob (by simp [hOuts]) rfl
        exact ⟨hR2, hC2, reqMapOk_union hv.buf_syms_nodup hPMem.1 hP3a hPLen (boxSafe_take hObSafe _) hPBnd' (fun iv hiv => boxEvalOk_of_boxDimSub hObBnd hObSub iv (List.mem_of_mem_take hiv))⟩
    · simp only [hIntP, Bool.false_eq_true, ↓reduceIte] at hReqIn2; peel_monad at hReqIn2; rcases hReqIn2 with ⟨_, rfl, rfl⟩; exact ⟨hR2, hC2, hP3a⟩
  · peel_monad at hReqIn2; rcases hReqIn2 with ⟨_, rfl, rfl⟩; exact ⟨hR2, hC2, hP3a⟩
end MonoLoopCtx

/-- Single-loop bounds monotonicity: inside loop `sa.ref`, both `sfi.rawBounds` and `sfi.curBounds`
    satisfy `BoxDimSub fnEnv curEnv _ (reqBox b.sym)` for all non-constant buffers `b`. -/
theorem slideAndFoldOneLoop_bounds_mono {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    {parRaw parCur : List (Var × BoxExpr)} {ancOMV : List (LoopRef × Var)}
    {bfs0 bfs1 : List BufferFoldInfo} {nxt0 nxt1 : Nat} {sfi : ScopeFoldInfo}
    {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hStepEval : ∃ sVal : Int, evalPureInt fnEnv sanEnv sa.step = .ok sVal)
    (hIntCur : IntEnvWithOMV ap sa.ref
      (match sfi.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) curEnv)
    (hParComplete : ∀ b ∈ spec.buffers,
      ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
        pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧
        BoxSafe (fun _ => True) pRaw ∧ BoxSafe (fun _ => True) pCur ∧
        (b.sym ∉ spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true))
    (hParSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      (∀ pRaw, getBoxAssoc parRaw b.sym = some pRaw → BoxDimSub fnEnv curEnv pRaw (reqBox b.sym)) ∧
      (∀ pCur, getBoxAssoc parCur b.sym = some pCur → BoxDimSub fnEnv curEnv pCur (reqBox b.sym)))
    (hRun : slideAndFoldOneLoop ap sa parRaw parCur ancOMV bfs0 nxt0 = .ok (sfi, bfs1, nxt1)) :
    ∀ b ∈ spec.buffers, b.constant.isNone = true →
      (∀ rawB, getBoxAssoc sfi.rawBounds b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
      (∀ curB, getBoxAssoc sfi.curBounds b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym)) := by
  have hspec := ha.spec_eq; subst hspec
  unfold slideAndFoldOneLoop at hRun; peel_monad at hRun; rcases hRun with ⟨lBounds?, _, hRun⟩
  cases lBounds? with | none => simp [bind, Except.bind] at hRun | some lb =>
  peel_monad at hRun; rcases hRun with ⟨_, rfl, rawMap0, hRaw0, curMap0, hCur0, st1, hFoldLF, rfl, _, _⟩
  have hParRaw : BoxMapOk ap.spec fnEnv curEnv reqBox parRaw := fun b hb => let ⟨pR, _, h1, _, h3, _, h5, _, h7⟩ := hParComplete b hb; ⟨pR, h1, h3, h5, fun h => (h7 h).1, fun hnc => (hParSub b hb hnc).1 pR h1⟩
  have hParCur : BoxMapOk ap.spec fnEnv curEnv reqBox parCur := fun b hb => let ⟨_, pC, _, h2, _, h4, _, h6, h7⟩ := hParComplete b hb; ⟨pC, h2, h4, h6, fun h => (h7 h).2, fun hnc => (hParSub b hb hnc).2 pC h2⟩
  have hR0 := initCrop_mono ha hr1 hrLt hFindSa hAgree0 hStepEval hIntCur hParRaw hRaw0
  have hC0 := initCrop_mono ha hr1 hrLt hFindSa hAgree0 hStepEval hIntCur hParCur hCur0
  have hPM := foldlM_except_inv_rem (P := fun _ st => BoxMapOk ap.spec fnEnv curEnv reqBox st.rawMap ∧ BoxMapOk ap.spec fnEnv curEnv reqBox st.curMap ∧ ReqMapOk ap.spec fnEnv curEnv st.reqInL)
    (ap.resolved.loopFuncs sa.ref) _ st1 ⟨hR0, hC0, fun _ _ _ h => by simp [getBoxAssoc] at h⟩
    (fun _ fid rem stA stB _ ⟨hRA, hCA, hRqA⟩ hStep hRem =>
      let hOmvB := slideLoopFunc_foldlM_origMinVar_mono ap sa lb (ap.resolved.loopCrops sa.ref) parRaw parCur ancOMV rem stB st1 hRem
      slideLoopFunc_mono ha hr1 hrLt hFindSa hSound hAgree0 hReq hIntCur hParRaw hParCur
        (fun mv hm => hOmvB mv (slideLoopFunc_origMinVar_mono ap sa lb (ap.resolved.loopCrops sa.ref) parRaw parCur ancOMV stA stB fid hStep mv hm)) hOmvB hRA hCA hRqA hStep) hFoldLF
  intro b hb hnc; obtain ⟨rB, hrB, _, _, _, hrS⟩ := hPM.1 b hb; obtain ⟨cB, hcB, _, _, _, hcS⟩ := hPM.2.1 b hb
  exact ⟨fun _ h => by rw [hrB, Option.some.injEq] at h; exact h ▸ hrS hnc, fun _ h => by rw [hcB, Option.some.injEq] at h; exact h ▸ hcS hnc⟩

private theorem foldlM_append_prefix {α β γ ε : Type} {f : List α × β → γ → Except ε (List α × β)}
    (hApp : ∀ l b x l' b', f (l, b) x = .ok (l', b') → ∃ a, l' = l ++ [a]) :
    ∀ (xs : List γ) (l0 : List α) (b0 : β) (lF : List α) (bF : β), xs.foldlM f (l0, b0) = .ok (lF, bF) → ∃ tail, lF = l0 ++ tail
  | [], _, _, _, _, h => by simp only [List.foldlM_nil] at h; peel_monad at h; exact ⟨[], by simp [h.1]⟩
  | x :: rest, l0, b0, lF, bF, h => by
    rw [List.foldlM_cons] at h; peel_monad at h; rcases h with ⟨⟨l1, b1⟩, h1, h⟩
    obtain ⟨a, rfl⟩ := hApp l0 b0 x l1 b1 h1; obtain ⟨tail, hEq⟩ := foldlM_append_prefix hApp rest (l0 ++ [a]) b1 lF bF h
    exact ⟨a :: tail, by simpa [List.append_assoc] using hEq⟩

/-- **Top-Level Stage 3a Monotonicity (`slideAndFold_mono_reqBox`)**:
    given a concrete `ReqBoxValid` witness, root monotonicity, and step evaluability,
    every `rawBoundsAt r` and `curBoundsAt r` satisfies `BoxDimSub` against `reqBox`
    under any runtime environment agreeing on scope 0 and satisfying `FoldIntEnv fp r curEnv`,
    and every `sfi.loopBounds` evaluates cleanly under `parEnv` satisfying `FoldIntEnv fp (parentOf r) parEnv`. -/
theorem slideAndFold_mono_reqBox {spec : PipelineSpec} {ap : AnalyzedPipeline} {fp : FoldedPipeline}
    {fnEnv : PureExprEnv} {rootEnv sanEnv : Env} {reqBox : Var → Box}
    (ha : AnalyzedValid spec ap)
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hRSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc ap.rootBounds b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym))
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hSteps : ∀ r, 1 ≤ r → r < spec.loops.size → ∀ node, spec.loops.get? r = some node →
      ∃ s : Int, evalPureInt fnEnv rootEnv node.step = .ok s)
    (hRun : slideAndFold ap = .ok fp) :
    (∀ r < spec.loops.size, ∀ curEnv : Env,
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v) →
      FoldIntEnv fp r curEnv →
      ∀ b ∈ spec.buffers, b.constant.isNone = true →
        (∀ rawB, fp.rawBoundsAt r b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
        (∀ curB, fp.curBoundsAt r b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym))) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size → ∀ sfi, fp.findScopeFold? r = some sfi →
      ∀ parEnv : Env,
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → parEnv v = sanEnv v) →
      FoldIntEnv fp (spec.loops.parentOf r) parEnv →
      ∃ lo hi : Int, evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lo, some hi)) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hf := slideAndFold_valid ha hRun
  have hUnpack := hRun; unfold slideAndFold at hUnpack; peel_monad at hUnpack; rcases hUnpack with ⟨⟨sfs, bfsFin, nxtFin⟩, hAll, bfs3, _, rfl⟩
  set scRes := scheduleConcurrency ap sfs bfsFin nxtFin
  set fp : FoldedPipeline := { base := ap, scopeFolds := sfs, scopeConcs := scRes.1, bufFolds := bfs3, nextVarId := scRes.2.2 }
  have hSfsLen := hf.scopeFolds_len; have hSfsRefs := hf.scopeFolds_refs; have hSfsFind := sfs_find?_of_refs hSfsRefs
  let MonoUpTo (targetR : LoopRef) (curEnv : Env) (bound : Nat) : Prop :=
    (∀ k ≤ bound, ap.spec.loops.Ancestor k targetR → ∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
      (∀ rawB, fp.rawBoundsAt k b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
      (∀ curB, fp.curBoundsAt k b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym))) ∧
    (∀ k, 1 ≤ k → k ≤ bound → ap.spec.loops.Ancestor (ap.spec.loops.parentOf k) targetR →
      ∀ sfi, fp.findScopeFold? k = some sfi → ∃ lo hi : Int, evalPureInterval fnEnv curEnv sfi.loopBounds = .ok (some lo, some hi))
  have hCore : ∀ (targetR : LoopRef), targetR < ap.spec.loops.size → ∀ (curEnv : Env),
      (∀ v, OkVarAtScope ap.spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v) → FoldIntEnv fp targetR curEnv → MonoUpTo targetR curEnv (ap.spec.loops.size - 1) := by
    intro targetR _ curEnv hAg0 hFoldInt; unfold slideAndFoldAllLoops at hAll
    have hPMono := foldlM_except_inv_rem (P := fun done acc => acc.1.length = done.length ∧ (∀ idx < acc.1.length, acc.1[idx]? = sfs[idx]?) ∧ MonoUpTo targetR curEnv done.length)
      (List.range (ap.spec.loops.size - 1)) _ (sfs, bfsFin, nxtFin)
      ⟨rfl, fun _ h => by simp at h, fun k hk _ b hb hnc => by
        obtain rfl : k = 0 := by simp at hk; exact hk
        obtain ⟨bx, hbx, _, hSf, _⟩ := ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hb
        have hbx' : getBoxAssoc ap.rootBounds b.sym = some bx := by simpa [AnalyzedPipeline.scopeBoundsAt] using hbx
        have hSub0 := boxDimSub_agreeOn hSf (fun v hv0 => (hAg0 v hv0).symm) (hRSub b hb hnc bx hbx')
        exact ⟨fun _ h => by simp only [fp, FoldedPipeline.rawBoundsAt, beq_self_eq_true, ↓reduceIte, hbx', Option.some.injEq] at h; exact h ▸ hSub0,
               fun _ h => by simp only [fp, FoldedPipeline.curBoundsAt, beq_self_eq_true, ↓reduceIte, hbx', Option.some.injEq] at h; exact h ▸ hSub0⟩,
        fun k hk1 hk0 => by simp at hk0; omega⟩
      (fun done i rem ⟨l, bfs, nxt⟩ ⟨l', bfs', nxt'⟩ hSplit ⟨hLLen, hLAgree, hBndD, hLBD⟩ hStep hRem => by
        obtain ⟨hiEq, hiLt⟩ := range_split_eq hSplit; set r : LoopRef := i + 1; set par : LoopRef := ap.spec.loops.parentOf r
        have hr1 : 1 ≤ r := Nat.succ_pos i; have hrLt : r < ap.spec.loops.size := by dsimp [LoopRef, r]; unfold LoopNest.size at hiLt ⊢; omega
        have hParLt : par < r := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
        have hParLeD : par ≤ done.length := by dsimp [LoopRef, r, par] at *; omega
        have hParLtSz : par < ap.spec.loops.size := Nat.lt_trans hParLt hrLt; have hLLenI : l.length = i := hLLen.trans hiEq.symm
        cases hFindSa : ap.findScope? r with | none => simp [r, hFindSa, bind, Except.bind] at hStep | some sa =>
        simp only [r, hFindSa] at hStep; obtain ⟨node, hNode, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hFindSa; have hSaRef := hsv.ref_eq
        have hLFind : ∀ k, 1 ≤ k → k ≤ done.length → l.find? (fun s => s.ref == k) = fp.findScopeFold? k := fun k hk1 hkLe => by
          have hkI : k - 1 < l.length := by dsimp [LoopRef] at *; omega
          have hkS : k - 1 < sfs.length := by rw [hSfsLen]; dsimp [LoopRef] at *; omega
          obtain ⟨sk, hsk, _⟩ := hSfsRefs (k - 1) hkS
          have h1 := (sfs_find?_of_refs fun j hj => let ⟨sj, hsj, hrj⟩ := hSfsRefs j (by rw [hSfsLen]; omega); ⟨sj, (hLAgree j hj).trans hsj, hrj⟩).1 (k - 1) hkI sk ((hLAgree (k - 1) hkI).trans hsk)
          have h2 := hSfsFind.1 (k - 1) hkS sk hsk; rw [Nat.sub_add_cancel hk1] at h1 h2; dsimp only [fp, FoldedPipeline.findScopeFold?]; rw [h1, h2]
        have ⟨parRaw, parCur, sfi, hParRawEq, hParCurEq, hOne, hL'Eq⟩ : ∃ parRaw parCur sfi,
            (∀ v, getBoxAssoc parRaw v = fp.rawBoundsAt par v) ∧ (∀ v, getBoxAssoc parCur v = fp.curBoundsAt par v) ∧
            slideAndFoldOneLoop ap sa parRaw parCur (omvsOf ap l par) bfs nxt = .ok (sfi, bfs', nxt') ∧ l' = l ++ [sfi] := by
          peel_monad at hStep; rcases hStep with ⟨_, rfl, hStep⟩
          by_cases hp0 : par = 0
          · have hp0' : ap.spec.loops.parentOf (i + 1) = 0 := hp0
            simp only [hp0', beq_self_eq_true, ↓reduceIte] at hStep; peel_monad at hStep; rcases hStep with ⟨_, rfl, ⟨sfi, _, _⟩, hOne, rfl, rfl, rfl⟩
            exact ⟨ap.rootBounds, ap.rootBounds, sfi, fun v => by simp [fp, FoldedPipeline.rawBoundsAt, par, r, hp0'], fun v => by simp [fp, FoldedPipeline.curBoundsAt, par, r, hp0'], by simpa [omvsOf, par, r, hp0'] using hOne, rfl⟩
          · obtain ⟨psf, _, hPsfFind, _⟩ := hf.scopeFolds_complete par (Nat.pos_of_ne_zero hp0) hParLtSz
            have hne : (ap.spec.loops.parentOf (i + 1) == 0) = false := beq_false_of_ne hp0
            have hLPsf : l.find? (fun s => s.ref == ap.spec.loops.parentOf (i + 1)) = some psf := (hLFind par (Nat.pos_of_ne_zero hp0) hParLeD).trans hPsfFind
            simp only [hne, Bool.false_eq_true, ↓reduceIte, hLPsf] at hStep; peel_monad at hStep; rcases hStep with ⟨_, rfl, ⟨sfi, _, _⟩, hOne, rfl, rfl, rfl⟩
            exact ⟨psf.rawBounds, psf.curBounds, sfi, fun v => by dsimp only [fp, FoldedPipeline.rawBoundsAt]; rw [beq_false_of_ne hp0, hPsfFind]; rfl,
              fun v => by dsimp only [fp, FoldedPipeline.curBoundsAt]; rw [beq_false_of_ne hp0, hPsfFind]; rfl, by simpa [omvsOf, par, r] using hOne, rfl⟩
        subst hL'Eq
        obtain ⟨_, hSfsEq⟩ := foldlM_append_prefix (fun l0 ⟨_, _⟩ x l1 b1 hSt => by
          dsimp only at hSt; cases hF : ap.findScope? (x + 1) with | none => simp [hF, bind, Except.bind] at hSt | some _ =>
          simp only [hF] at hSt; peel_monad at hSt; rcases hSt with ⟨_, rfl, hSt⟩; split_ifs at hSt
          · peel_monad at hSt; rcases hSt with ⟨_, rfl, ⟨sfiX, _, _⟩, _, rfl, _⟩; exact ⟨sfiX, rfl⟩
          · cases hFp : l0.find? (fun s => s.ref == ap.spec.loops.parentOf (x + 1)) with | none => simp [hFp, bind, Except.bind] at hSt | some _ =>
            simp only [hFp] at hSt; peel_monad at hSt; rcases hSt with ⟨_, rfl, ⟨sfiX, _, _⟩, _, rfl, _⟩; exact ⟨sfiX, rfl⟩) rem (l ++ [sfi]) (bfs', nxt') sfs (bfsFin, nxtFin) hRem
        have hNewAgree : ∀ idx < (l ++ [sfi]).length, (l ++ [sfi])[idx]? = sfs[idx]? := fun idx hidx => by rw [hSfsEq, List.getElem?_append_left hidx]
        have hSfiFind : fp.findScopeFold? r = some sfi := hSfsFind.1 i (by rw [hSfsLen]; unfold LoopNest.size at hrLt; omega) sfi
          (by have h1 := hNewAgree i (by simp [hLLenI]); rw [List.getElem?_append_right (by omega)] at h1; simpa [hLLenI] using h1.symm)
        have hParCompAll : ∀ b ∈ ap.spec.buffers, ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
            pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧ BoxSafe (fun _ => True) pRaw ∧ BoxSafe (fun _ => True) pCur ∧ (b.sym ∉ ap.spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true) :=
          fun b hb => let ⟨pR, pC, hR, hC, hRL, hCL, hRS, hCS, hBnd⟩ := hf.bounds_complete par hParLtSz b hb; ⟨pR, pC, (hParRawEq b.sym).trans hR, (hParCurEq b.sym).trans hC, hRL, hCL, boxSafe_true_of_okVar hRS, boxSafe_true_of_okVar hCS, hBnd⟩
        refine ⟨by simp [hLLen], hNewAgree, ?_, ?_⟩
        · intro k hkLe hAncK b hb hnc
          have hkLeR : k ≤ r := by simp only [List.length_append, List.length_singleton] at hkLe; dsimp [LoopRef, r]; omega
          by_cases hlt : k < r; · exact hBndD k (by dsimp [LoopRef, r] at *; omega) hAncK b hb hnc
          · obtain rfl : k = r := by dsimp [LoopRef] at *; omega
            have hAncPar := LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hAncK
            have hIntR : IntEnvWithOMV ap sa.ref (match sfi.origMinVar? with | some mv => (sa.ref, mv) :: omvsOf ap l par | none => omvsOf ap l par) curEnv := by
              refine ⟨hFoldInt.1, hFoldInt.2.1, fun a ha1 hAnc => hFoldInt.2.2.1 a ha1 (LoopNest.Ancestor.trans (hSaRef ▸ hAnc) hAncK), fun a mv hMem _ => ?_⟩
              have hOfPar : (a, mv) ∈ omvsOf ap l par → ∃ n, curEnv mv = some (.int n) := fun hP => by
                obtain ⟨s, hsL, hAP, hmo, hEqA⟩ := mem_omvsOf_iff.mp hP; dsimp only at hEqA; subst hEqA
                obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hsL; have hjS : j < sfs.length := by rw [hSfsLen]; omega
                have hInSfs : sfs[j]? = some s := by have h1 := hLAgree j hj; rw [List.getElem?_eq_getElem hj, hgj] at h1; exact h1.symm
                obtain ⟨s', hs', hRef'⟩ := hSfsRefs j hjS; rw [hInSfs, Option.some.injEq] at hs'; subst s'
                exact hFoldInt.2.2.2 s.ref s mv (by rw [hRef']; exact Nat.succ_pos j) (LoopNest.Ancestor.trans ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mp hAP) hAncPar)
                  (by dsimp only [fp, FoldedPipeline.findScopeFold?]; rw [hRef']; exact hSfsFind.1 j hjS s hInSfs) hmo
              cases hO : sfi.origMinVar? with
              | none => rw [hO] at hMem; exact hOfPar hMem
              | some _ => rw [hO] at hMem; rcases List.mem_cons.mp hMem with hEqP | hInPar
                          · rcases Prod.mk.inj hEqP with ⟨rfl, rfl⟩; exact hFoldInt.2.2.2 r sfi mv hr1 hAncK hSfiFind hO
                          · exact hOfPar hInPar
            obtain ⟨hRawSub, hCurSub⟩ := slideAndFoldOneLoop_bounds_mono ha (hSaRef ▸ hr1) (hSaRef ▸ hrLt) (hSaRef ▸ hFindSa) hSound hAg0 hReq
              (let ⟨sVal, hS⟩ := hSteps r hr1 hrLt node hNode; ⟨sVal, (hsv.eval_step hSound).trans hS⟩) hIntR hParCompAll
              (fun b' hb' hnc' => let ⟨h1, h2⟩ := hBndD par hParLeD hAncPar b' hb' hnc'; ⟨fun pR hpR => h1 pR ((hParRawEq b'.sym).symm.trans hpR), fun pC hpC => h2 pC ((hParCurEq b'.sym).symm.trans hpC)⟩) hOne b hb hnc
            exact ⟨fun rawB hRaw => hRawSub rawB (by simpa [fp, FoldedPipeline.rawBoundsAt, beq_false_of_ne (Nat.ne_of_gt hr1), hSfiFind] using hRaw),
                   fun curB hCur => hCurSub curB (by simpa [fp, FoldedPipeline.curBoundsAt, beq_false_of_ne (Nat.ne_of_gt hr1), hSfiFind] using hCur)⟩
        · intro k hk1 hkLe hAncParK sfiK hFindK
          have hkLeR : k ≤ r := by simp only [List.length_append, List.length_singleton] at hkLe; dsimp [LoopRef, r]; omega
          by_cases hlt : k < r; · exact hLBD k hk1 (by dsimp [LoopRef, r] at *; omega) hAncParK sfiK hFindK
          · obtain rfl : k = r := by dsimp [LoopRef] at *; omega
            rw [hSfiFind, Option.some.injEq] at hFindK; subst sfiK
            exact slideAndFoldOneLoop_loopBounds_eval ha (hSaRef ▸ hr1) (hSaRef ▸ hrLt)
              (fun b hb => let ⟨_, pC, _, h2, _, h4, _, h6, h7⟩ := hParCompAll b hb; ⟨pC, h2, h4, h6, fun h => (h7 h).2⟩)
              (fun b hb hnc bx hbx => (hBndD par hParLeD hAncParK b hb hnc).2 bx ((hParCurEq b.sym).symm.trans hbx)) hOne) hAll
    simpa [List.length_range] using hPMono.2.2
  exact ⟨fun r hr curEnv hAg0 hFI => (hCore r hr curEnv hAg0 hFI).1 r (by omega) (LoopNest.Ancestor.refl r),
         fun r hr1 hrLt sfi hFind parEnv hAg0 hFI =>
           (hCore _ (Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt) parEnv hAg0 hFI).2 r hr1 (by omega) (LoopNest.Ancestor.refl _) sfi hFind⟩

end Slinky.Builder
