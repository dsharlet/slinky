/-
Root-scope bounds certification and monotonicity (computeRootBounds_props, computeRootBounds_mono).
-/

module

public import Slinky.Builder.Analyze.Sanitize

@[expose] public section

namespace Slinky.Builder

/-! ### Section 2: General `foldlM` Induction & Root Bounds Certification -/

theorem foldlM_except_inv {α β ε : Type} {f : β → α → Except ε β}
    {P : List α → β → Prop} :
    ∀ (xs : List α) (init res : β),
      P [] init →
      (∀ (done : List α) (a : α) (rem : List α) (s s' : β),
        xs = done ++ a :: rem → P done s → f s a = .ok s' → P (done ++ [a]) s') →
      xs.foldlM f init = .ok res →
      P xs res
  | [], _, _, hInit, _, hRun => by simp only [List.foldlM_nil] at hRun; peel_monad at hRun; exact hRun ▸ hInit
  | x :: rest, init, res, hInit, hStep, hRun => by
    simp only [List.foldlM_cons, bind, Except.bind] at hRun
    cases hx : f init x with | error _ => simp [hx] at hRun | ok mid =>
    exact foldlM_except_inv (P := fun done s => P (x :: done) s) rest mid res (hStep [] x rest init mid rfl hInit hx)
      (fun done a rem s s' heq hd hs => by simpa using hStep (x :: done) a rem s s' (by simp [heq]) hd hs) (by simpa [hx] using hRun)

theorem foldl_inv {α β : Type} {f : β → α → β} {P : List α → β → Prop} :
    ∀ (xs : List α) (init : β),
      P [] init →
      (∀ (done : List α) (a : α) (rem : List α) (s : β),
        xs = done ++ a :: rem → P done s → P (done ++ [a]) (f s a)) →
      P xs (xs.foldl f init)
  | [], _, hInit, _ => hInit
  | x :: rest, init, hInit, hStep =>
    foldl_inv (P := fun done s => P (x :: done) s) rest (f init x) (hStep [] x rest init rfl hInit)
      (fun done a rem s heq hd => by simpa using hStep (x :: done) a rem s (by simp [heq]) hd)

theorem unslicedDim_eq_of_isSome_eq :
    ∀ {s₁ s₂ : List (Option Expr)},
      s₁.length = s₂.length →
      (∀ d : Nat, (s₁[d]?.bind id).isSome = (s₂[d]?.bind id).isSome) →
      ∀ d : Nat, unslicedDim s₁ d = unslicedDim s₂ d := by
  intro s₁ s₂ hlen his d
  suffices ∀ (k : Nat) (xs ys : List (Option Expr)) (od : Nat), xs.length = ys.length →
      (∀ i : Nat, (xs[i]?.bind id).isSome = (ys[i]?.bind id).isSome) →
      (xs.zipIdx k).foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) od =
      (ys.zipIdx k).foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) od from this 0 s₁ s₂ d hlen his
  intro k xs; induction xs generalizing k with
  | nil => intro ys _ hl _; cases ys <;> simp_all
  | cons x rx ih =>
    intro ys od hl hi; cases ys with | nil => simp at hl | cons y ry =>
    simp only [List.zipIdx_cons, List.foldl_cons, show x.isSome = y.isSome by simpa using hi 0]
    exact ih (k + 1) ry _ (by simpa using hl) (fun i => by simpa using hi (i + 1))

/-- Dimension-wise symbolic-to-concrete monotonicity predicate against a concrete `Box`. -/
def BoxDimSub (fnEnv : PureExprEnv) (env : Env) (symBox : BoxExpr) (concBox : Box) : Prop :=
  symBox.length = concBox.length ∧
  ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
    symBox[d]? = some siv → concBox[d]? = some civ →
    ∃ oi, evalPureInterval fnEnv env siv = .ok oi ∧
      OptIntervalSubset oi (some civ.min, some civ.max)

private theorem evalEmptyInterval_sub (fnEnv : PureExprEnv) (env : Env) (civ : Interval) :
    ∃ oi, evalPureInterval fnEnv env emptyIntervalExpr = .ok oi ∧ OptIntervalSubset oi (some civ.min, some civ.max) :=
  ⟨(some 1, some 0), (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., evalPureInt_const ..⟩, Or.inl ⟨1, 0, rfl, rfl, by omega⟩⟩

theorem boxDimSub_emptyReplicate (fnEnv : PureExprEnv) (env : Env) (concBox : Box) :
    BoxDimSub fnEnv env (List.replicate concBox.length emptyIntervalExpr) concBox :=
  ⟨by simp, fun _ _ civ hsiv _ => by simp only [List.getElem?_replicate] at hsiv; split at hsiv <;> [exact Option.some.inj hsiv ▸ evalEmptyInterval_sub fnEnv env civ; simp at hsiv]⟩

theorem boxDimSub_boxUnion {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr} {conc : Box}
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (ha : BoxDimSub fnEnv env a conc) (hb : BoxDimSub fnEnv env b conc) :
    BoxDimSub fnEnv env (boxUnion a b) conc :=
  ⟨by simp [boxUnion, ha.1, hb.1], boxUnion_mono_bounded haS hbS ha.2 hb.2⟩

theorem boxDimSub_boxIntersect {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr} {conc : Box}
    (hbS : BoxSafe (fun _ => True) b)
    (ha : BoxDimSub fnEnv env a conc) (hb : BoxDimSub fnEnv env b conc) :
    BoxDimSub fnEnv env (boxIntersect a b) conc :=
  ⟨by simp [boxIntersect, ha.1, hb.1], boxIntersect_mono_bounded hbS ha.2 hb.2⟩

theorem boxDimSub_padBoxEmpty {fnEnv : PureExprEnv} {env : Env} {a : BoxExpr} {conc : Box}
    (hLen : a.length ≤ conc.length)
    (ha : ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
      a[d]? = some siv → conc[d]? = some civ →
      ∃ oi, evalPureInterval fnEnv env siv = .ok oi ∧
        OptIntervalSubset oi (some civ.min, some civ.max)) :
    BoxDimSub fnEnv env (padBoxEmpty conc.length a) conc := by
  refine ⟨padBoxEmpty_length conc.length a, fun d siv civ hsiv hciv => ?_⟩
  have hlt : d < conc.length := (List.getElem?_eq_some_iff.mp hciv).1
  unfold padBoxEmpty at hsiv; split at hsiv
  · by_cases hda : d < a.length
    · rw [List.getElem?_append_left hda] at hsiv; exact ha d siv civ hsiv hciv
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hda), List.getElem?_replicate] at hsiv
      simp only [show d - a.length < conc.length - a.length by omega, ↓reduceIte, Option.some.injEq] at hsiv; exact hsiv ▸ evalEmptyInterval_sub fnEnv env civ
  · have _ : a.length = conc.length := by omega
    rw [List.getElem?_take] at hsiv; simp only [hlt, ↓reduceIte] at hsiv; exact ha d siv civ hsiv hciv

theorem boxDimSub_bounded_eval {fnEnv : PureExprEnv} {env : Env} {symBox : BoxExpr} {concBox : Box}
    (hBnd : isBoundedBox symBox = true) (hSub : BoxDimSub fnEnv env symBox concBox) :
    ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
      symBox[d]? = some siv → concBox[d]? = some civ →
      ∃ lo hi, evalPureInterval fnEnv env siv = .ok (some lo, some hi) ∧
        OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max) := fun d siv civ hsiv hciv => by
  obtain ⟨⟨o1, o2⟩, hev, hsub⟩ := hSub.2 d siv civ hsiv hciv
  have hb := List.all_eq_true.mp hBnd siv (List.mem_of_getElem? hsiv)
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hb
  rcases hb with ⟨⟨_, hla⟩, ⟨_, hha⟩⟩; rw [evalPureInterval_iff] at hev
  cases o1 with | none => simp [hla, OptEndpointEval] at hev | some lo =>
  cases o2 with | none => simp [hha, OptEndpointEval] at hev | some hi => exact ⟨lo, hi, (evalPureInterval_iff ..).mpr hev, hsub⟩

/-- Helper: `Sanitizer.EnvSoundAt` at `locals = []` weakens to any `locals` disjoint from `externalSyms`. -/
theorem envSoundAt_weaken_locals {fnEnv : PureExprEnv} {san : Sanitizer}
    {rootEnv sanEnv : Env} {locals : List Var}
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hDisj : ∀ x ∈ san.externalSyms, x ∉ locals) :
    san.EnvSoundAt fnEnv locals rootEnv sanEnv sanEnv :=
  ⟨hSound.1, hDisj, hSound.2.2.1, fun v hv _ => hSound.2.2.2.1 v hv (by simp), hSound.2.2.2.2⟩

private theorem list_mapM_except_eq_of_getElem? {α β γ ε : Type} {f₁ : α → Except ε γ} {f₂ : β → Except ε γ} :
    ∀ {xs : List α} {ys : List β}, xs.length = ys.length →
      (∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → f₁ a = f₂ b) → xs.mapM f₁ = ys.mapM f₂
  | [], [], _, _ => rfl
  | [], _ :: _, hl, _ | _ :: _, [], hl, _ => by simp at hl
  | x :: rx, y :: ry, hl, heq => by
    simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure, heq 0 x y rfl rfl,
      list_mapM_except_eq_of_getElem? (by simpa using hl) (fun i a b ha hb => heq (i + 1) a b (by simpa using ha) (by simpa using hb))]

private abbrev evalInputCrop (fnEnv : PureExprEnv) (ρ : Env) (base : Option Int × Option Int) (ic : IntervalExpr) :=
  do let cLo ← match ic.min with | some e => do let v ← evalPureInt fnEnv ρ e; .ok (some v) | none => .ok none
     let cHi ← match ic.max with | some e => do let v ← evalPureInt fnEnv ρ e; .ok (some v) | none => .ok none
     .ok (optIntervalIntersect base (cLo, cHi))
private theorem evalInputCrop_eq (fnEnv : PureExprEnv) (ρ : Env) (base : Option Int × Option Int) (ic : IntervalExpr) :
    evalInputCrop fnEnv ρ base ic = (do let pair ← evalPureInterval fnEnv ρ ic; .ok (optIntervalIntersect base pair)) := by
  unfold evalInputCrop evalPureInterval
  rcases ic.min with _ | e1 <;> rcases ic.max with _ | e2 <;> simp only [bind, Except.bind, Except.map]
  · cases evalPureInt fnEnv ρ e2 <;> rfl
  · cases evalPureInt fnEnv ρ e1 <;> rfl
  · cases evalPureInt fnEnv ρ e1 <;> cases evalPureInt fnEnv ρ e2 <;> rfl
private theorem evalInputCrop_congr {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env} {base : Option Int × Option Int}
    {ic₁ ic₂ : IntervalExpr} (h : evalPureInterval fnEnv ρ₁ ic₁ = evalPureInterval fnEnv ρ₂ ic₂) :
    evalInputCrop fnEnv ρ₁ base ic₁ = evalInputCrop fnEnv ρ₂ base ic₂ := by rw [evalInputCrop_eq, evalInputCrop_eq, h]
private theorem collectOutputDimBounds_mem {f : Func} {slices : List (Option Expr)} {outBoxes : List Box} {v : Var}
    (hSome : (collectOutputDimBounds f slices outBoxes v).isSome = true) : ∃ o ∈ f.outputs, v ∈ o.dims := by
  let P (m : Var → Option Interval) : Prop := (m v).isSome = true → ∃ o ∈ f.outputs, v ∈ o.dims
  unfold collectOutputDimBounds at hSome
  refine foldl_inv (P := fun _ m => P m) (f.outputs.zip outBoxes) (fun _ => none) (by simp [P]) ?_ hSome
  rintro _ ⟨o, ob⟩ _ m hp hm; refine foldl_inv (P := fun _ m => P m) o.dims.zipIdx m hm ?_; rintro _ ⟨dv, d⟩ _ m' hq hm'
  have hdv : dv ∈ o.dims := let ⟨k, hk, hget⟩ := List.getElem_of_mem (show (dv, d) ∈ o.dims.zipIdx by simp [hq]); by
    rw [List.getElem_zipIdx] at hget; exact (Prod.mk.inj hget).1 ▸ List.getElem_mem (by simpa using hk)
  dsimp only; cases ob[unslicedDim slices d]? with
  | none => exact hm'
  | some _ => intro h; by_cases hvd : v = dv <;>
      [exact ⟨o, (List.of_mem_zip (show (o, ob) ∈ f.outputs.zip outBoxes by simp [hp])).1, hvd ▸ hdv⟩;
       exact hm' (by simp only [beq_false_of_ne hvd, Bool.false_eq_true, ↓reduceIte] at h; exact h)]

/-- Helper: bridge from sanitized `evalFuncInputBounds` in `sanEnv` to original `evalFuncInputBounds` in `rootEnv`. -/
theorem evalFuncInputBounds_sanitized_eq {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {fnEnv : PureExprEnv} {rootEnv sanEnv : Env}
    (hv : ResolvedValid spec sched)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    (hInit : san.initVarId = sched.nextVarId)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    {sf : SanitizedFunc} (hfMem : sf.orig ∈ spec.funcs)
    {sinp : SanitizedFuncInput}
    (hLenB : sinp.bounds.length = sinp.orig.bounds.length)
    (hLenIC : sinp.inputCrop.length = sinp.orig.inputCrop.length)
    (hLenOS : sinp.outputSlice.length = sinp.orig.outputSlice.length)
    (hShapeOS : ∀ d : Nat, (sinp.outputSlice[d]?.bind id).isSome = (sinp.orig.outputSlice[d]?.bind id).isSome)
    (hICGetEq : ∀ (d : Nat) (icS icO : IntervalExpr),
      sinp.inputCrop[d]? = some icS → sinp.orig.inputCrop[d]? = some icO →
      icS.min.isSome = icO.min.isSome ∧ icS.max.isSome = icO.max.isSome ∧
      evalPureInterval fnEnv sanEnv icS = evalPureInterval fnEnv rootEnv icO)
    (hEvIB : ∀ {dimBounds : Var → Option Interval},
      san.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv sanEnv →
      (∀ v, (dimBounds v).isSome = true →
        v ∈ ((sf.orig.outputs.head?.map (·.dims)).getD []) ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) →
      ∀ (d : Nat) (ivS ivO : IntervalExpr),
        sinp.bounds[d]? = some ivS → sinp.orig.bounds[d]? = some ivO →
        evalIntervalBounds fnEnv sanEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO)
    {concOutBoxes : List Box} {concInBox : List (Option Int × Option Int)}
    (hConc : evalFuncInputBounds fnEnv rootEnv sf.orig sinp.orig concOutBoxes = .ok concInBox) :
    evalFuncInputBounds fnEnv sanEnv sf.toFunc sinp.toFuncInput concOutBoxes = .ok concInBox := by
  set outDims := (sf.orig.outputs.head?.map (·.dims)).getD []
  obtain ⟨o0, ho0Head, ho0Mem⟩ : ∃ o0, sf.orig.outputs.head? = some o0 ∧ o0 ∈ sf.orig.outputs := by
    cases ho : sf.orig.outputs with | nil => exact absurd ho (hv.funcs_outputs_nonempty sf.orig hfMem) | cons o0 _ => exact ⟨o0, rfl, List.mem_cons_self⟩
  have hOutDimsEq : outDims = o0.dims := by simp [outDims, ho0Head]
  have hOutDisj : ∀ x ∈ san.externalSyms, x ∉ outDims := fun x hx hmem =>
    let ⟨_, _, _, hdvNot, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o0 ho0Mem
    (List.mem_append.mp (hExt ▸ hx)).elim (hdvNot x (hOutDimsEq ▸ hmem)).1 (hdvNot x (hOutDimsEq ▸ hmem)).2.1
  have hDimEq : collectOutputDimBounds sf.toFunc sinp.toFuncInput.outputSlice concOutBoxes =
      collectOutputDimBounds sf.orig sinp.orig.outputSlice concOutBoxes := by
    simp only [collectOutputDimBounds, SanitizedFunc.toFunc, SanitizedFuncInput.toFuncInput, unslicedDim_eq_of_isSome_eq hLenOS hShapeOS]
  have hDimLoc : ∀ v, (collectOutputDimBounds sf.orig sinp.orig.outputSlice concOutBoxes v).isSome = true →
      v ∈ outDims ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms := fun v hSome => by
    obtain ⟨o, hoMem, hvInO⟩ := collectOutputDimBounds_mem hSome
    have hvInO0 := hv.funcs_dims_homog sf.orig hfMem o0 ho0Mem o hoMem v hvInO
    have hvLt : v.id < san.initVarId := by
      have := mem_funcs_le_specMaxVarId hfMem; have : v.id ≤ funcOutputMaxVarId o0 := foldl_max_mem_le (·.id) hvInO0
      have : funcOutputMaxVarId o0 ≤ funcMaxVarId sf.orig := Nat.le_trans (foldl_max_mem_le funcOutputMaxVarId ho0Mem) (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))
      rw [hInit, hv.nextVarId_eq]; unfold LoopNest.size; omega
    exact ⟨hOutDimsEq ▸ hvInO0, hvLt, fun h => hOutDisj v h (hOutDimsEq ▸ hvInO0)⟩
  unfold evalFuncInputBounds at hConc ⊢; rw [hDimEq, ← hConc]
  apply list_mapM_except_eq_of_getElem? (by simp [SanitizedFuncInput.toFuncInput, hLenB])
  intro i p1 p2 hp1 hp2
  have hlt1 : i < sinp.bounds.length := by have := (List.getElem?_eq_some_iff.mp hp1).1; simpa [SanitizedFuncInput.toFuncInput] using this
  have hlt2 : i < sinp.orig.bounds.length := hLenB ▸ hlt1
  simp only [SanitizedFuncInput.toFuncInput, List.getElem?_zipIdx, List.getElem?_eq_getElem hlt1,
    List.getElem?_eq_getElem hlt2, Nat.zero_add, Option.map_some, Option.some.injEq] at hp1 hp2; subst hp1; subst hp2
  simp only [bind, Except.bind, hEvIB (envSoundAt_weaken_locals hSound hOutDisj) hDimLoc i _ _ (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)]
  cases evalIntervalBounds fnEnv rootEnv (collectOutputDimBounds sf.orig sinp.orig.outputSlice concOutBoxes) sinp.orig.bounds[i] with
  | error _ => rfl
  | ok base =>
    dsimp only [SanitizedFuncInput.toFuncInput]
    by_cases hlt : i < sinp.inputCrop.length
    · have h1 := List.getElem?_eq_getElem hlt; have h2 := List.getElem?_eq_getElem (hLenIC ▸ hlt)
      obtain ⟨hMinSh, hMaxSh, hEvIv⟩ := hICGetEq i _ _ h1 h2
      rw [h1, h2]; dsimp only; rw [hMinSh, hMaxSh]; split <;> [exact evalInputCrop_congr hEvIv; rfl]
    · rw [List.getElem?_eq_none (Nat.le_of_not_lt hlt), List.getElem?_eq_none (by omega)]

/-- Minimal safety & lookup properties of `sanFuncs` needed by root and loop bounds analysis. -/
structure SanFuncsReady (spec : PipelineSpec) (sched : ResolvedSchedule)
    (san : Sanitizer) (sanFuncs : List SanitizedFunc) : Prop where
  nodup : (sanFuncs.map (fun sf => sf.orig.id)).Nodup
  complete : ∀ f ∈ spec.funcs, ∃ sf, sanFuncs.find? (fun x => x.orig.id == f.id) = some sf ∧ sf.orig = f
  mem_spec : ∀ sf ∈ sanFuncs, sf.orig ∈ spec.funcs
  inputs_len : ∀ sf ∈ sanFuncs, sf.inputs.length = sf.orig.inputs.length
  inputs_safe : ∀ sf ∈ sanFuncs, ∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
    sf.inputs[i]? = some sinp → sf.orig.inputs[i]? = some inp →
    sinp.orig = inp ∧
    sinp.bounds.length = inp.bounds.length ∧
    sinp.inputCrop.length = inp.inputCrop.length ∧
    sinp.outputSlice.length = inp.outputSlice.length ∧
    (∀ d : Nat, (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome) ∧
    BoxSafe (OkVarAtScope spec sched san 0) sinp.inputCrop ∧
    (∀ iv ∈ sinp.bounds,
      (∀ e, iv.min = some e → ExprSafe (OkVarAtScope spec sched san 0) e) ∧
      (∀ e, iv.max = some e → ExprSafe (OkVarAtScope spec sched san 0) e))

/-- Sanitized-vs-original evaluation equivalence bundle for `sanFuncs` (for `analyze_mono_reqBox`). -/
structure SanFuncsEvalEq (fnEnv : PureExprEnv) (san : Sanitizer) (rootEnv sanEnv : Env)
    (sanFuncs : List SanitizedFunc) : Prop where
  inputCrop_eq : ∀ sf ∈ sanFuncs, ∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
    sf.inputs[i]? = some sinp → sf.orig.inputs[i]? = some inp →
    ∀ (d : Nat) (icS icO : IntervalExpr),
      sinp.inputCrop[d]? = some icS → inp.inputCrop[d]? = some icO →
      icS.min.isSome = icO.min.isSome ∧ icS.max.isSome = icO.max.isSome ∧
      evalPureInterval fnEnv sanEnv icS = evalPureInterval fnEnv rootEnv icO
  bounds_eq : ∀ sf ∈ sanFuncs, ∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
    sf.inputs[i]? = some sinp → sf.orig.inputs[i]? = some inp →
    ∀ {dimBounds : Var → Option Interval},
      san.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv sanEnv →
      (∀ v, (dimBounds v).isSome = true →
        v ∈ ((sf.orig.outputs.head?.map (·.dims)).getD []) ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) →
      ∀ (d : Nat) (ivS ivO : IntervalExpr),
        sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
        evalIntervalBounds fnEnv sanEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO

/-- Concrete `reqBox` hypotheses extracted from `FunctionalInputsSufficient`. -/
structure ReqBoxValid (fnEnv : PureExprEnv) (spec : PipelineSpec) (rootEnv : Env)
    (reqBox : Var → Box) : Prop where
  ranks : ∀ b ∈ spec.buffers, (reqBox b.sym).length = b.dims.length
  extOut_cov : ∀ v ∈ spec.outputs, ∀ ob, rootEnv.lookupBuf v = some ob →
    ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
      OptIntervalSubset (some (ob.dim d).min, some (ob.dim d).max) (some iv.min, some iv.max)
  backward_closed : ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs,
    ∃ inOptBox,
      evalFuncInputBounds fnEnv rootEnv f inp (f.outputs.map fun o => reqBox o.buffer) = .ok inOptBox ∧
      ∀ (d : Nat) (oi : Option Int × Option Int) (iv : Interval),
        inOptBox[d]? = some oi → (reqBox inp.buffer)[d]? = some iv →
        OptIntervalSubset oi (some iv.min, some iv.max)
  padded_cov : ∀ f ∈ spec.funcs, ∀ copyOp, f.kind = .copy copyOp true →
    ∀ o ∈ f.outputs, ∀ padInp, f.inputs[1]? = some padInp →
      ∀ (d : Nat) (ivO ivP : Interval),
        (reqBox o.buffer)[d]? = some ivO → (reqBox padInp.buffer)[d]? = some ivP →
        OptIntervalSubset (some ivO.min, some ivO.max) (some ivP.min, some ivP.max)

theorem findSanFunc?_eq_some_iff {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    (hsfr : SanFuncsReady spec sched san sanFuncs) {fid : FuncId} {sf : SanitizedFunc} :
    sanFuncs.find? (fun x => x.orig.id == fid) = some sf ↔ sf ∈ sanFuncs ∧ sf.orig.id = fid :=
  list_find?_eq_some_of_nodup_key (key := fun (x : SanitizedFunc) => x.orig.id) hsfr.nodup

theorem sanFunc_input_safe {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    {sf : SanitizedFunc} (hsf : sf ∈ sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs) :
    sinp.orig ∈ sf.orig.inputs ∧
    BoxSafe (OkVarAtScope spec sched san 0) sinp.inputCrop ∧
    (∀ iv ∈ sinp.bounds,
      (∀ e, iv.min = some e → ExprSafe (OkVarAtScope spec sched san 0) e) ∧
      (∀ e, iv.max = some e → ExprSafe (OkVarAtScope spec sched san 0) e)) := by
  obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hsinp
  have hiO : i < sf.orig.inputs.length := hsfr.inputs_len sf hsf ▸ hi
  obtain ⟨hOrig, _, _, _, _, hIC, hB⟩ := hsfr.inputs_safe sf hsf i sinp sf.orig.inputs[i]
    (by rw [List.getElem?_eq_getElem hi, hgi]) (List.getElem?_eq_getElem hiO)
  exact ⟨hOrig ▸ List.getElem_mem hiO, hIC, hB⟩

theorem computeInputBounds_safe_at_scope {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    (hv : ResolvedValid spec sched)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    {r : LoopRef} (hr : r < spec.loops.size)
    {sf : SanitizedFunc} (hsf : sf ∈ sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {outBoxes : List BoxExpr}
    (hBoxes : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec sched san r) ob) :
    BoxSafe (OkVarAtScope spec sched san r)
      (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) := by
  have hAnc := LoopNest.root_ancestor hv.tree_wf hr
  obtain ⟨_, hICSafe, hBSafe⟩ := sanFunc_input_safe hsfr hsf hsinp
  refine computeInputBounds_safe hBoxes (fun iv hiv => ?_)
    (fun iv hiv => intervalSafe_mono (fun _ => okVarAtScope_mono hAnc) (hICSafe iv hiv))
  obtain ⟨h1, h2⟩ := hBSafe iv hiv
  exact ⟨fun e he => let ⟨hp, hnb, hvs⟩ := h1 e he; ⟨hp, hnb, fun v hvm _ => okVarAtScope_mono hAnc (hvs v hvm)⟩,
         fun e he => let ⟨hp, hnb, hvs⟩ := h2 e he; ⟨hp, hnb, fun v hvm _ => okVarAtScope_mono hAnc (hvs v hvm)⟩⟩

theorem boxSafe_true_of_okVar {okVar : Var → Prop} {box : BoxExpr} (h : BoxSafe okVar box) :
    BoxSafe (fun _ => True) box :=
  fun iv hiv => intervalSafe_mono (fun _ _ => trivial) (h iv hiv)

theorem mapM_ok_iff_getElem {α β ε : Type} {g : α → Except ε β}
    {xs : List α} {ys : List β} (h : xs.mapM g = .ok ys) :
    ys.length = xs.length ∧
    ∀ (i : Nat) (a : α), xs[i]? = some a → ∃ b, ys[i]? = some b ∧ g a = .ok b :=
  let ⟨hLen, hAll⟩ := list_mapM_except_ok_iff.mp h
  ⟨hLen, fun i a ha => let hi : i < ys.length := hLen ▸ (List.getElem?_eq_some_iff.mp ha).1
    ⟨ys[i]'hi, List.getElem?_eq_getElem hi, hAll i a (ys[i]'hi) ha (List.getElem?_eq_getElem hi)⟩⟩

theorem mapM_option_of_except {α β ε : Type} {f : α → Option β} {g : α → Except ε β}
    (hg : ∀ a b, g a = Except.ok b → f a = some b) :
    ∀ {xs : List α} {ys : List β}, xs.mapM g = Except.ok ys → xs.mapM f = some ys := fun h =>
  let ⟨hl, hall⟩ := list_mapM_except_ok_iff.mp h
  list_mapM_option_eq_some_iff.mpr ⟨hl, fun i a b ha hb => hg a b (hall i a b ha hb)⟩

theorem mapM_option_getElem {α β : Type} {f : α → Option β} :
    ∀ {xs : List α} {ys : List β},
      xs.mapM f = some ys →
      ys.length = xs.length ∧
      ∀ (i : Nat) (a : α), xs[i]? = some a → ∃ b, ys[i]? = some b ∧ f a = some b := fun {_ ys} h =>
  let ⟨hLen, hAll⟩ := list_mapM_option_eq_some_iff.mp h
  ⟨hLen, fun i a ha => let hi : i < ys.length := hLen ▸ (List.getElem?_eq_some_iff.mp ha).1
    ⟨ys[i]'hi, List.getElem?_eq_getElem hi, hAll i a (ys[i]'hi) ha (List.getElem?_eq_getElem hi)⟩⟩

theorem mapM_option_congr {α β : Type} {f g : α → Option β} :
    ∀ {xs : List α}, (∀ a ∈ xs, f a = g a) → xs.mapM f = xs.mapM g
  | [], _ => rfl
  | x :: rest, h => by
    simp only [List.mapM_cons, h x List.mem_cons_self, mapM_option_congr (fun a ha => h a (List.mem_cons_of_mem _ ha))]

theorem getBoxAssoc_of_mem_nodup {m : List (Var × BoxExpr)} (hnd : (m.map Prod.fst).Nodup)
    {v : Var} {box : BoxExpr} (hmem : (v, box) ∈ m) :
    getBoxAssoc m v = some box := by
  simp [getBoxAssoc, (list_find?_eq_some_of_nodup_key (key := Prod.fst) hnd).mpr ⟨hmem, rfl⟩]

/-! ### Private Helpers for Root-Bounds Certification & Monotonicity -/

section RootBoundsHelpers

variable {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer} {sanFuncs : List SanitizedFunc}

private abbrev constBox (cb : ConstBuffer) : BoxExpr := cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩
private abbrev isIntBuf (spec : PipelineSpec) (b : BufferExpr) : Prop := b.sym ∉ spec.inputs ∧ b.constant.isNone = true
private abbrev BufMapInv (spec : PipelineSpec) (P : BufferExpr → BoxExpr → Prop) (m : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc m b.sym = some box → P b box
private abbrev rawInBox (sf : SanitizedFunc) (sinp : SanitizedFuncInput) (obs : List BoxExpr) : BoxExpr :=
  computeInputBounds sf.toFunc sinp.toFuncInput obs

private theorem buf_eq_of_sym_eq (hv : ResolvedValid spec sched)
    {a b : BufferExpr} (ha : a ∈ spec.buffers) (hb : b ∈ spec.buffers) (heq : a.sym = b.sym) : a = b :=
  Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨ha, rfl⟩).symm.trans
    ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, heq.symm⟩))
private theorem extOut_lookup_mem {extOutBoxes : List (Var × BoxExpr)} (hnd : (extOutBoxes.map Prod.fst).Nodup)
    {v : Var} {box : BoxExpr} (hg : getBoxAssoc extOutBoxes v = some box) : (v, box) ∈ extOutBoxes := by
  unfold getBoxAssoc at hg; split_some hg : extOutBoxes.find? (fun p => p.1 == v) => ⟨k, bx⟩, hf
  peel_monad at hg; subst hg; exact let ⟨hm, hk⟩ := (list_find?_eq_some_of_nodup_key (key := Prod.fst) hnd).mp hf; hk ▸ hm
private theorem bufMapInv_union {P : BufferExpr → BoxExpr → Prop} (hv : ResolvedValid spec sched)
    {m : List (Var × BoxExpr)} {b : BufferExpr} {box : BoxExpr} (hm : BufMapInv spec P m)
    (hb : b ∈ spec.buffers) (hP : P b box) (hJoin : ∀ prev, P b prev → P b (boxUnion prev box)) :
    BufMapInv spec P (unionBoxAssoc m b.sym box) := fun x hx bx hg => by
  by_cases hxs : x.sym = b.sym
  · obtain rfl := buf_eq_of_sym_eq hv hx hb hxs; rw [getBoxAssoc_union_self] at hg
    cases hp : getBoxAssoc m x.sym <;> simp only [hp, Option.some.injEq] at hg <;> subst hg
    · exact hP
    · exact hJoin _ (hm x hx _ hp)
  · rw [getBoxAssoc_union_ne _ _ hxs] at hg; exact hm x hx bx hg
private theorem func_out_not_in_inputs (hv : ResolvedValid spec sched)
    {f : Func} (hf : f ∈ spec.funcs) {o : FuncOutput} (ho : o ∈ f.outputs) : o.buffer ∉ spec.inputs :=
  fun hi => let ⟨_, _, _, hNoP⟩ := hv.inputs_valid o.buffer hi; hNoP f hf o ho rfl
private theorem func_out_not_const (hv : ResolvedValid spec sched) {f : Func} (hf : f ∈ spec.funcs)
    {o : FuncOutput} (ho : o ∈ f.outputs) {b : BufferExpr} (hb : b ∈ spec.buffers) (hcb : b.constant.isSome = true) :
    o.buffer ≠ b.sym := (hv.buffers_disjoint_args_lets b hb).2.2 hcb f hf o ho
private theorem outBoxes_buf_get (hv : ResolvedValid spec sched) {f : Func} (hf : f ∈ spec.funcs)
    {rb : List (Var × BoxExpr)} {outBoxes : List BoxExpr}
    (hMap : f.outputs.mapM (fun o => getBoxAssoc rb o.buffer) = some outBoxes)
    {j : Nat} {o : FuncOutput} {ob : BoxExpr} (hgo : f.outputs[j]? = some o) (hgob : outBoxes[j]? = some ob) :
    ∃ b ∈ spec.buffers, b.sym = o.buffer ∧ b.sym ∉ spec.inputs ∧ b.constant.isNone = true ∧ getBoxAssoc rb b.sym = some ob := by
  obtain ⟨ob', hob', hget⟩ := (mapM_option_getElem hMap).2 j o hgo; rw [hgob, Option.some.injEq] at hob'; subst hob'
  have hoMem := List.mem_of_getElem? hgo; obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid f hf o hoMem
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  exact ⟨b, hbM.1, hbM.2, hbM.2 ▸ func_out_not_in_inputs hv hf hoMem,
    by cases hc : b.constant with | none => rfl | some _ => exact absurd hbM.2.symm (func_out_not_const hv hf hoMem hbM.1 (by simp [hc])),
    hbM.2 ▸ hget⟩
private theorem func_outs_nodup (hv : ResolvedValid spec sched) {f : Func} (hf : f ∈ spec.funcs) :
    (f.outputs.map (·.buffer)).Nodup := by
  have hnd := hv.all_out_bufs_nodup; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hf
  have hSplit : spec.funcs = spec.funcs.take k ++ f :: spec.funcs.drop (k + 1) := by
    conv_lhs => rw [← List.take_append_drop k spec.funcs]; rw [List.drop_eq_getElem_cons hk, hgk]
  rw [hSplit, List.flatMap_append, List.flatMap_cons] at hnd; exact (List.nodup_append.mp (List.nodup_append.mp hnd).2.1).1
private theorem constBox_props (hCR : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → b.dims.length = cb.dims.length)
    {b : BufferExpr} (hb : b ∈ spec.buffers) {cb : ConstBuffer} (hcb : b.constant = some cb) :
    (constBox cb).length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) (constBox cb) ∧ isBoundedBox (constBox cb) = true :=
  ⟨by simp [constBox, hCR b hb cb hcb],
   fun iv hiv => by rcases List.mem_map.mp hiv with ⟨_, _, rfl⟩; exact ⟨fun _ h => by simp at h; subst h; exact exprSafe_const _ _, fun _ h => by simp at h; subst h; exact exprSafe_const _ _⟩,
   List.all_eq_true.mpr fun iv hiv => by rcases List.mem_map.mp hiv with ⟨_, _, rfl⟩; rfl⟩
private theorem foldl_keyLocal {α β γ : Type} {f : β → α → β} {obs : β → Var → γ} {key : α → Var} {upd : α → γ → γ}
    (hNe : ∀ s a w, w ≠ key a → obs (f s a) w = obs s w) (hEq : ∀ s a, obs (f s a) (key a) = upd a (obs s (key a))) :
    ∀ {xs : List α}, (xs.map key).Nodup → ∀ (s0 : β),
      (∀ a ∈ xs, obs (xs.foldl f s0) (key a) = upd a (obs s0 (key a))) ∧
      (∀ w, (∀ a ∈ xs, key a ≠ w) → obs (xs.foldl f s0) w = obs s0 w)
  | [], _, _ => ⟨by simp, fun _ _ => rfl⟩
  | x :: rest, hnd, s0 => by
    simp only [List.map_cons, List.nodup_cons] at hnd
    have ⟨ihHit, ihPres⟩ := foldl_keyLocal hNe hEq hnd.2 (f s0 x)
    exact ⟨fun a ha => by
        simp only [List.foldl_cons]
        rcases List.mem_cons.mp ha with rfl | hmr
        · rw [ihPres (key a) (fun y hy h => hnd.1 (List.mem_map.mpr ⟨y, hy, h⟩)), hEq]
        · rw [ihHit a hmr, hNe s0 x (key a) (fun h => hnd.1 (List.mem_map.mpr ⟨a, hmr, h⟩))],
      fun w hw => by simp only [List.foldl_cons]; rw [ihPres w (fun y hy => hw y (List.mem_cons_of_mem _ hy)), hNe s0 x w (Ne.symm (hw x List.mem_cons_self))]⟩
private theorem initConstRootBounds_getBoxAssoc (hv : ResolvedValid spec sched)
    (init : List (Var × BoxExpr)) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    getBoxAssoc (initConstRootBounds spec.buffers init) b.sym =
      match b.constant with | some cb => some (constBox cb) | none => getBoxAssoc init b.sym :=
  (foldl_keyLocal (obs := getBoxAssoc) (key := fun (a : BufferExpr) => a.sym)
    (upd := fun (a : BufferExpr) prev => match a.constant with | some cb => some (constBox cb) | none => prev)
    (fun s a w hw => by cases a.constant with | none => rfl | some _ => exact getBoxAssoc_set_ne s _ hw)
    (fun s a => by cases a.constant with | none => rfl | some _ => exact getBoxAssoc_set_self s _ _)
    hv.buf_syms_nodup init).1 b hb
private theorem finalizeRootBounds_getBoxAssoc (hv : ResolvedValid spec sched)
    (rb1 rq1 : List (Var × BoxExpr)) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    (getBoxAssoc (finalizeRootBounds spec rb1 rq1).1 b.sym, getBoxAssoc (finalizeRootBounds spec rb1 rq1).2 b.sym) =
    (let emp := List.replicate b.dims.length emptyIntervalExpr
     if b.sym ∈ spec.inputs then (some ((getBoxAssoc rq1 b.sym).getD emp), some ((getBoxAssoc rq1 b.sym).getD emp))
     else if b.constant.isSome then (getBoxAssoc rb1 b.sym, some ((getBoxAssoc rq1 b.sym).getD emp))
     else (some ((getBoxAssoc rb1 b.sym).getD emp), getBoxAssoc rq1 b.sym)) := by
  unfold finalizeRootBounds
  refine (foldl_keyLocal (obs := fun st w => (getBoxAssoc st.1 w, getBoxAssoc st.2 w)) (key := fun (a : BufferExpr) => a.sym)
    (upd := fun (a : BufferExpr) p => let emp := List.replicate a.dims.length emptyIntervalExpr
      if a.sym ∈ spec.inputs then (some (p.2.getD emp), some (p.2.getD emp))
      else if a.constant.isSome then (p.1, some (p.2.getD emp)) else (some (p.1.getD emp), p.2))
    ?_ ?_ hv.buf_syms_nodup (rb1, rq1)).1 b hb
  · intro ⟨rb, rq⟩ a w hw; dsimp only
    by_cases h1 : a.sym ∈ spec.inputs; · simp [h1, getBoxAssoc_set_ne _ _ hw]
    by_cases h2 : a.constant.isSome = true; · simp [h1, h2, getBoxAssoc_set_ne _ _ hw]
    cases getBoxAssoc rb a.sym <;> simp [h1, h2, getBoxAssoc_set_ne _ _ hw]
  · intro ⟨rb, rq⟩ a; dsimp only
    by_cases h1 : a.sym ∈ spec.inputs; · simp [h1, getBoxAssoc_set_self]
    by_cases h2 : a.constant.isSome = true; · simp [h1, h2, getBoxAssoc_set_self]
    cases h : getBoxAssoc rb a.sym <;> simp [h, h1, h2, getBoxAssoc_set_self]
private theorem finalizeRootBounds_pres_nonIn (hv : ResolvedValid spec sched)
    {rb1 rq1 : List (Var × BoxExpr)} {b : BufferExpr} (hb : b ∈ spec.buffers)
    (hni : b.sym ∉ spec.inputs) {box : BoxExpr} (hg : getBoxAssoc rb1 b.sym = some box) :
    getBoxAssoc (finalizeRootBounds spec rb1 rq1).1 b.sym = some box := by
  have hF := congrArg Prod.fst (finalizeRootBounds_getBoxAssoc hv rb1 rq1 hb)
  by_cases hc : b.constant.isSome = true <;> simp [hni, hc, hg] at hF <;> exact hF

private abbrev RootOutSpec (spec : PipelineSpec) (outs : List FuncOutput) (rb0 rq0 rb : List (Var × BoxExpr)) : Prop :=
  (∀ v, (∀ o ∈ outs, o.buffer ∈ spec.outputs ∨ o.buffer ≠ v) → getBoxAssoc rb v = getBoxAssoc rb0 v) ∧
  (∀ o ∈ outs, o.buffer ∉ spec.outputs → ∃ bExpr, spec.findBuffer? o.buffer = some bExpr ∧
    let reqBox := (getBoxAssoc rq0 o.buffer).getD (List.replicate bExpr.dims.length emptyIntervalExpr)
    reqBox.length = bExpr.dims.length ∧ isBoundedBox reqBox = true ∧ getBoxAssoc rb o.buffer = some reqBox)

private abbrev RootPadSpec (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr) (rq1 rq2 : List (Var × BoxExpr)) : Prop :=
  ((∀ copyOp, sf.orig.kind ≠ .copy copyOp true) ∧ rq2 = rq1) ∨
  (∃ copyOp s0 padInp o ob padBuf, sf.orig.kind = .copy copyOp true ∧ sf.inputs = [s0, padInp] ∧ sf.orig.outputs = [o] ∧
    outBoxes = [ob] ∧ spec.findBuffer? padInp.orig.buffer = some padBuf ∧
    (ob.take padBuf.dims.length).length = padBuf.dims.length ∧ isBoundedBox (ob.take padBuf.dims.length) = true ∧
    rq2 = unionBoxAssoc rq1 padBuf.sym (ob.take padBuf.dims.length))

private abbrev RootInStep (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr)
    (rqA : List (Var × BoxExpr)) (sinp : SanitizedFuncInput) (rqB : List (Var × BoxExpr)) : Prop :=
  ∃ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf ∧
    ((isIntBuf spec inBuf ∧ (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧
        isBoundedBox (rawInBox sf sinp outBoxes) = true ∧ rqB = unionBoxAssoc rqA inBuf.sym (rawInBox sf sinp outBoxes)) ∨
      (¬ isIntBuf spec inBuf ∧
        (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] → o.buffer ∈ spec.outputs →
          (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧ isBoundedBox (rawInBox sf sinp outBoxes) = true) ∧
        rqB = unionBoxAssoc rqA inBuf.sym (padBoxEmpty inBuf.dims.length (rawInBox sf sinp outBoxes))))

private theorem rootPropagateFunc_elim (hv : ResolvedValid spec sched) (hsfr : SanFuncsReady spec sched san sanFuncs)
    {rb0 rq0 rb2 rq2 : List (Var × BoxExpr)} {fid : FuncId}
    (hStep : rootPropagateFunc spec sanFuncs (rb0, rq0) fid = .ok (rb2, rq2)) :
    ∃ sf outBoxes rq1, sanFuncs.find? (fun x => x.orig.id == fid) = some sf ∧
      RootOutSpec spec sf.orig.outputs rb0 rq0 rb2 ∧
      sf.orig.outputs.mapM (fun o => getBoxAssoc rb2 o.buffer) = some outBoxes ∧
      (∀ (P : List SanitizedFuncInput → List (Var × BoxExpr) → Prop), P [] rq0 →
        (∀ doneI sinp remI rqA rqB, sf.inputs = doneI ++ sinp :: remI → P doneI rqA →
          RootInStep spec sf outBoxes rqA sinp rqB → P (doneI ++ [sinp]) rqB) → P sf.inputs rq1) ∧
      RootPadSpec spec sf outBoxes rq1 rq2 := by
  unfold rootPropagateFunc at hStep; simp only [bind, Except.bind] at hStep
  cases hFindSf : sanFuncs.find? (fun x => x.orig.id == fid) with | none => simp [hFindSf] at hStep | some sf =>
  simp only [hFindSf] at hStep
  have hsfMem := List.mem_of_find?_eq_some hFindSf; have hfMem := hsfr.mem_spec sf hsfMem
  split at hStep; · simp at hStep
  rename_i rb1 hOutFold; split at hStep; · simp at hStep
  rename_i outBoxes hOutBoxes; split at hStep; · simp at hStep
  rename_i rq1 hInFold
  have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc rb1 o.buffer) = some outBoxes :=
    mapM_option_of_except (fun o ob ho => by cases h0 : getBoxAssoc rb1 o.buffer <;> simp_all) hOutBoxes
  have hPadBoth : rb2 = rb1 ∧ RootPadSpec spec sf outBoxes rq1 rq2 := by
    cases hk : sf.orig.kind with
    | call _ _ _ => simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; exact ⟨hStep.1.symm, Or.inl ⟨by simp [hk], hStep.2.symm⟩⟩
    | copy copyOp isPadded =>
      cases isPadded with
      | false => simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; exact ⟨hStep.1.symm, Or.inl ⟨by simp [hk], hStep.2.symm⟩⟩
      | true =>
        obtain ⟨_, _, o, _, _, hInO, hOutO, _⟩ := (hv.copy_struct sf.orig hfMem copyOp true hk).2.2.1 rfl
        have hInLen : sf.inputs.length = 2 := by rw [hsfr.inputs_len sf hsfMem, hInO]; rfl
        have hOBLen : outBoxes.length = 1 := by rw [(mapM_option_getElem hOutBoxesOpt).1, hOutO]; rfl
        rcases hsi : sf.inputs with _ | ⟨s0, _ | ⟨padInp, _ | _⟩⟩ <;> simp [hsi] at hInLen
        rcases hob : outBoxes with _ | ⟨ob, _ | _⟩ <;> simp [hob] at hOBLen
        simp only [hk, hsi, hob] at hStep
        cases hfbP : spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hStep | some padBuf =>
        simp only [hfbP] at hStep; split at hStep; · simp at hStep
        rename_i hNB; simp only [Except.ok.injEq, Prod.mk.injEq] at hStep
        exact ⟨hStep.1.symm, Or.inr ⟨copyOp, s0, padInp, o, ob, padBuf, hk, hsi, hOutO, rfl, hfbP, by grind, by grind, hStep.2.symm⟩⟩
  obtain ⟨rfl, hPad⟩ := hPadBoth
  have hOutInv : RootOutSpec spec sf.orig.outputs rb0 rq0 rb2 := by
    refine foldlM_except_inv (P := fun doneO rb => RootOutSpec spec doneO rb0 rq0 rb) sf.orig.outputs rb0 rb2 ⟨fun _ _ => rfl, by simp⟩ ?_ hOutFold
    intro doneO o _ rbA rbB hSplitO ⟨hPres, hDone⟩ hStepO
    by_cases hoExt : o.buffer ∈ spec.outputs
    · simp only [hoExt, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO
      exact ⟨fun v hv => hPres v fun x hx => hv x (by simp [hx]), fun x hx hxne =>
        (List.mem_append.mp hx).elim (hDone x · hxne) (fun h2 => by simp at h2; subst h2; exact absurd hoExt hxne)⟩
    · simp only [hoExt, ↓reduceIte] at hStepO
      cases hfb : spec.findBuffer? o.buffer with | none => simp [hfb] at hStepO | some bExpr =>
      simp only [hfb] at hStepO; split at hStepO; · simp at hStepO
      rename_i hNB; simp only [Except.ok.injEq] at hStepO; subst hStepO
      have hoNd : ∀ x ∈ doneO, x.buffer ≠ o.buffer := fun x hx heq => by
        have hnd := func_outs_nodup hv hfMem; rw [hSplitO, List.map_append, List.map_cons, List.nodup_append] at hnd
        exact hnd.2.2 o.buffer (List.mem_map.mpr ⟨x, hx, heq⟩) o.buffer List.mem_cons_self rfl
      exact ⟨fun v hv => by rw [getBoxAssoc_set_ne _ _ ((hv o (by simp)).elim (fun h => absurd h hoExt) Ne.symm)]; exact hPres v fun x hx => hv x (by simp [hx]),
        fun x hx hxne => (List.mem_append.mp hx).elim
          (fun hxd => let ⟨bX, h1, h2, h3, h4⟩ := hDone x hxd hxne; ⟨bX, h1, h2, h3, by rw [getBoxAssoc_set_ne _ _ (hoNd x hxd)]; exact h4⟩)
          (fun hx1 => by simp at hx1; subst hx1; exact ⟨bExpr, hfb, by grind, by grind, getBoxAssoc_set_self _ _ _⟩)⟩
  refine ⟨sf, outBoxes, rq1, rfl, hOutInv, hOutBoxesOpt, fun P h0 hS => foldlM_except_inv (P := P) sf.inputs rq0 rq1 h0 (fun doneI sinp remI rqA rqB hSp hP hSt => ?_) hInFold, hPad⟩
  cases hfb : spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hSt | some inBuf =>
  simp only [hfb] at hSt; refine hS doneI sinp remI rqA rqB hSp hP ⟨inBuf, hfb, ?_⟩
  by_cases hInt : (!(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone) = true
  · simp only [hInt, ↓reduceIte] at hSt; split at hSt; · simp at hSt
    rename_i hNB; simp only [Except.ok.injEq] at hSt; simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hInt
    exact Or.inl ⟨hInt, by grind, by grind, hSt.symm⟩
  · simp only [hInt, Bool.false_eq_true, ↓reduceIte] at hSt; split_ifs at hSt with hBad; simp only [Except.ok.injEq] at hSt
    exact Or.inr ⟨fun ⟨h1, h2⟩ => by simp [h1, h2] at hInt, fun copyOp o hk ho hoExt => by simp [hk, ho, hoExt] at hBad; exact ⟨by grind, by grind⟩, hSt.symm⟩

private theorem rb2_bufMapInv {P : BufferExpr → BoxExpr → Prop} (hv : ResolvedValid spec sched)
    {sf : SanitizedFunc} {rb0 rb2 rq0 : List (Var × BoxExpr)} (hOut : RootOutSpec spec sf.orig.outputs rb0 rq0 rb2)
    (hRb0 : BufMapInv spec P rb0)
    (hNew : ∀ o ∈ sf.orig.outputs, o.buffer ∉ spec.outputs → ∀ bExpr, spec.findBuffer? o.buffer = some bExpr →
      let reqBox := (getBoxAssoc rq0 o.buffer).getD (List.replicate bExpr.dims.length emptyIntervalExpr)
      reqBox.length = bExpr.dims.length → isBoundedBox reqBox = true → P bExpr reqBox) :
    BufMapInv spec P rb2 := fun b hb box hg => by
  by_cases hHit : ∃ o ∈ sf.orig.outputs, o.buffer ∉ spec.outputs ∧ o.buffer = b.sym
  · obtain ⟨o, ho, hno, hob⟩ := hHit; obtain ⟨bExpr, hfb, hlen, hbnd, hget⟩ := hOut.2 o ho hno
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    obtain rfl := buf_eq_of_sym_eq hv hb hbM.1 (hob.symm.trans hbM.2.symm)
    rw [← hob, hget, Option.some.injEq] at hg; subst hg; exact hNew o ho hno b hfb hlen hbnd
  · rw [hOut.1 b.sym (fun o ho => if h : o.buffer ∈ spec.outputs then Or.inl h else Or.inr fun heq => hHit ⟨o, ho, h, heq⟩)] at hg
    exact hRb0 b hb box hg

private abbrev ReqSafe (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer) (b : BufferExpr) (box : BoxExpr) : Prop :=
  box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧ (isIntBuf spec b → isBoundedBox box = true)
private abbrev ReqEvalMono (spec : PipelineSpec) (rqA rqB : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ spec.buffers, isIntBuf spec b → ∀ prevBox, getBoxAssoc rqA b.sym = some prevBox →
    ∃ newBox, getBoxAssoc rqB b.sym = some newBox ∧ ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox
private theorem reqEvalMono_trans {a b c : List (Var × BoxExpr)} (h1 : ReqEvalMono spec a b) (h2 : ReqEvalMono spec b c) :
    ReqEvalMono spec a c := fun buf hb hi pb hp =>
  let ⟨mb, hm, s1⟩ := h1 buf hb hi pb hp; let ⟨nb, hn, s2⟩ := h2 buf hb hi mb hm
  ⟨nb, hn, fun fnEnv env => boxEvalSub_trans (s1 fnEnv env) (s2 fnEnv env)⟩
private theorem unionBoxAssoc_props (hv : ResolvedValid spec sched)
    {rqA : List (Var × BoxExpr)} {inBuf : BufferExpr} {addBox : BoxExpr} (hMem : inBuf ∈ spec.buffers)
    (hSafe : BufMapInv spec (ReqSafe spec sched san) rqA) (hAdd : ReqSafe spec sched san inBuf addBox) :
    BufMapInv spec (ReqSafe spec sched san) (unionBoxAssoc rqA inBuf.sym addBox) ∧
    ReqEvalMono spec rqA (unionBoxAssoc rqA inBuf.sym addBox) ∧
    (isIntBuf spec inBuf → ∃ newBox, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) inBuf.sym = some newBox ∧
      ∀ fnEnv env, BoxEvalSub fnEnv env addBox newBox) := by
  have hUn : ∀ prev, getBoxAssoc rqA inBuf.sym = some prev → isIntBuf spec inBuf →
      (∀ fnEnv env, BoxEvalSub fnEnv env prev (boxUnion prev addBox)) ∧
      (∀ fnEnv env, BoxEvalSub fnEnv env addBox (boxUnion prev addBox)) := fun prev hp hint => by
    obtain ⟨hPL, hPS, hPB⟩ := hSafe inBuf hMem prev hp
    have hI := fun (fnEnv : PureExprEnv) (env : Env) v (hU : evalPureBox fnEnv env (boxUnion prev addBox) = .ok v) =>
      evalPureBox_boxUnion_inv (hPL.trans hAdd.1.symm) (hPB hint) (hAdd.2.2 hint) (boxSafe_true_of_okVar hPS) (boxSafe_true_of_okVar hAdd.2.1) hU
    exact ⟨fun fnEnv env _ hU => let ⟨va, _, hva, _, hL, _⟩ := hI fnEnv env _ hU; ⟨va, hva, hL⟩,
           fun fnEnv env _ hU => let ⟨_, vb, _, hvb, _, hR⟩ := hI fnEnv env _ hU; ⟨vb, hvb, hR⟩⟩
  refine ⟨bufMapInv_union hv hSafe hMem hAdd (fun _ ⟨hl, hs, hb⟩ =>
      ⟨by rw [boxUnion_length, hl, hAdd.1, Nat.max_self], boxUnion_safe hs hAdd.2.1, fun h => isBoundedBox_boxUnion (hb h) (hAdd.2.2 h)⟩),
    fun b hb hint prev hprev => if hbs : b.sym = inBuf.sym then by
      obtain rfl := buf_eq_of_sym_eq hv hb hMem hbs; exact ⟨_, by rw [getBoxAssoc_union_self, hprev], (hUn prev hprev hint).1⟩
    else ⟨prev, by rw [getBoxAssoc_union_ne _ _ hbs]; exact hprev, fun fnEnv env => boxEvalSub_refl fnEnv env prev⟩,
    fun hint => by rw [getBoxAssoc_union_self]; cases hprev : getBoxAssoc rqA inBuf.sym with
      | none => exact ⟨addBox, rfl, fun fnEnv env => boxEvalSub_refl fnEnv env addBox⟩
      | some prev => exact ⟨_, rfl, (hUn prev hprev hint).2⟩⟩

private abbrev InpsCovered (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr)
    (inps : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
  ∀ sinp ∈ inps, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
    (isIntBuf spec inBuf → (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧ isBoundedBox (rawInBox sf sinp outBoxes) = true ∧
      ∃ rqBox, getBoxAssoc rq inBuf.sym = some rqBox ∧ ∀ fnEnv env, BoxEvalSub fnEnv env (rawInBox sf sinp outBoxes) rqBox) ∧
    (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] → o.buffer ∈ spec.outputs →
      (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧ isBoundedBox (rawInBox sf sinp outBoxes) = true)
private abbrev PadCovered (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr) (rq : List (Var × BoxExpr)) : Prop :=
  ∀ copyOp o ob padInp padBuf, sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
    sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf → isIntBuf spec padBuf →
    ∃ rqPad, getBoxAssoc rq padBuf.sym = some rqPad ∧ ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rqPad
private theorem inpsCovered_mono (hv : ResolvedValid spec sched) {sf : SanitizedFunc} {outBoxes : List BoxExpr}
    {inps : List SanitizedFuncInput} {rqA rqB : List (Var × BoxExpr)} (hM : ReqEvalMono spec rqA rqB)
    (hC : InpsCovered spec sf outBoxes inps rqA) : InpsCovered spec sf outBoxes inps rqB := fun sinp hsinp inBuf hfb =>
  let ⟨h1, h2⟩ := hC sinp hsinp inBuf hfb
  ⟨fun hint => let ⟨hl, hb, bx, hbx, hs⟩ := h1 hint
    let ⟨bx', hbx', hs'⟩ := hM inBuf ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).1 hint bx hbx
    ⟨hl, hb, bx', hbx', fun fnEnv env => boxEvalSub_trans (hs fnEnv env) (hs' fnEnv env)⟩, h2⟩

private structure RootFoldInv (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer)
    (sanFuncs : List SanitizedFunc) (extOutBoxes : List (Var × BoxExpr))
    (done : List FuncId) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop where
  ext : ∀ v box, (v, box) ∈ extOutBoxes → getBoxAssoc st.1 v = some box
  const : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → getBoxAssoc st.1 b.sym = some (constBox cb)
  rb : BufMapInv spec (fun b box => box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true) st.1
  rq : BufMapInv spec (ReqSafe spec sched san) st.2
  cov : ∀ fid ∈ done, ∀ sf, sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
    ∀ outBoxes, sf.orig.outputs.mapM (fun o => getBoxAssoc st.1 o.buffer) = some outBoxes →
      InpsCovered spec sf outBoxes sf.inputs st.2 ∧ PadCovered spec sf outBoxes st.2
  eq : ∀ fid ∈ done, ∀ sf, sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
    ∀ o ∈ sf.orig.outputs, o.buffer ∉ spec.outputs → ∀ b, spec.findBuffer? o.buffer = some b →
      getBoxAssoc st.1 o.buffer = some ((getBoxAssoc st.2 o.buffer).getD (List.replicate b.dims.length emptyIntervalExpr))
  uncon : ∀ v, (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ v) → getBoxAssoc st.2 v = none
  unprod : ∀ b ∈ spec.buffers, b.sym ∉ spec.outputs → b.constant.isNone = true →
    spec.findProducer? b.sym = none → getBoxAssoc st.1 b.sym = none

private theorem rootPropagateFunc_props_step (hv : ResolvedValid spec sched)
    (hsfr : SanFuncsReady spec sched san sanFuncs) {extOutBoxes : List (Var × BoxExpr)}
    (hExtOutMap : extOutBoxes.map Prod.fst = spec.outputs) {done rem : List FuncId} {fid : FuncId}
    {rb0 rq0 rb2 rq2 : List (Var × BoxExpr)} (hSplit : sched.order = done ++ fid :: rem)
    (hInv : RootFoldInv spec sched san sanFuncs extOutBoxes done (rb0, rq0))
    (hStep : rootPropagateFunc spec sanFuncs (rb0, rq0) fid = .ok (rb2, rq2)) :
    RootFoldInv spec sched san sanFuncs extOutBoxes (done ++ [fid]) (rb2, rq2) := by
  have hRootLt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  have hFidNotInDone : fid ∉ done := fun hm => by
    have hnd := hv.order_nodup; rw [hSplit, List.nodup_append] at hnd; exact hnd.2.2 fid hm fid List.mem_cons_self rfl
  obtain ⟨sf, outBoxes, rq1, hFindSf, hOut, hOutBoxesOpt, hInFold, hPad⟩ := rootPropagateFunc_elim hv hsfr hStep
  have ⟨hsfMem, hsfId⟩ := (findSanFunc?_eq_some_iff hsfr).mp hFindSf; have hfMem := hsfr.mem_spec sf hsfMem
  have hRb2Safe := rb2_bufMapInv hv hOut hInv.rb fun o _ _ bExpr hfb hlen hbnd => by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    refine ⟨hlen, ?_, hbnd⟩
    cases hrq : getBoxAssoc rq0 o.buffer with
    | none => exact boxSafe_replicate_empty _
    | some bx => exact (hInv.rq bExpr hbM.1 bx (hbM.2 ▸ hrq)).2.1
  have hRb2PresDoneOut : ∀ fid' ∈ done, ∀ sf', sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
      ∀ o' ∈ sf'.orig.outputs, getBoxAssoc rb2 o'.buffer = getBoxAssoc rb0 o'.buffer :=
    fun fid' hfid' sf' hfsf' o' ho' => hOut.1 o'.buffer fun o ho => Or.inr fun heq => by
      have ⟨hsf'Mem, hsf'Id⟩ := (findSanFunc?_eq_some_iff hsfr).mp hfsf'
      have hf'Eq : sf'.orig = sf.orig := Option.some.inj
        (((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hsfr.mem_spec sf' hsf'Mem, o', ho', heq.symm⟩).symm.trans
          ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩))
      exact hFidNotInDone (by rw [← hsfId, ← hf'Eq, hsf'Id]; exact hfid')
  have hOutBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec sched san 0) ob := fun ob hob => by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hob
    obtain ⟨b, hb, _, _, _, hget⟩ := outBoxes_buf_get hv hfMem hOutBoxesOpt
      (List.getElem?_eq_getElem ((mapM_option_getElem hOutBoxesOpt).1 ▸ hk)) (by rw [List.getElem?_eq_getElem hk, hgk])
    exact (hRb2Safe b hb ob hget).2.1
  let PIn (doneI : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
    BufMapInv spec (ReqSafe spec sched san) rq ∧
    (∀ v, (∀ sinp ∈ doneI, sinp.orig.buffer ≠ v) → getBoxAssoc rq v = getBoxAssoc rq0 v) ∧
    ReqEvalMono spec rq0 rq ∧ InpsCovered spec sf outBoxes doneI rq
  have ⟨hRq1Safe, hRq1Pres, hRq1Mono, hRq1Done⟩ : PIn sf.inputs rq1 := by
    refine hInFold PIn ⟨hInv.rq, fun _ _ => rfl, fun _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩, fun _ h => by simp at h⟩ ?_
    rintro doneI sinp remI rqA rqB hSplitI ⟨hSafeA, hPresA, hMonoA, hDoneIA⟩ ⟨inBuf, hfb, hCase⟩
    have hInM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hRawSafe := computeInputBounds_safe_at_scope hv hsfr hRootLt hsfMem (sinp := sinp) (by rw [hSplitI]; simp) hOutBoxesSafe
    obtain ⟨addBox, rfl, hAdd, hIntC, hExtC⟩ : ∃ addBox, rqB = unionBoxAssoc rqA inBuf.sym addBox ∧ ReqSafe spec sched san inBuf addBox ∧
        (isIntBuf spec inBuf → (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧ isBoundedBox (rawInBox sf sinp outBoxes) = true ∧ addBox = rawInBox sf sinp outBoxes) ∧
        (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] → o.buffer ∈ spec.outputs →
          (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧ isBoundedBox (rawInBox sf sinp outBoxes) = true) :=
      hCase.elim (fun ⟨_, hL, hB, hE⟩ => ⟨_, hE, ⟨hL, hRawSafe, fun _ => hB⟩, fun _ => ⟨hL, hB, rfl⟩, fun _ _ _ _ _ => ⟨hL, hB⟩⟩)
        (fun ⟨hNI, hEC, hE⟩ => ⟨_, hE, ⟨padBoxEmpty_length _ _, boxSafe_padBoxEmpty hRawSafe, fun h => absurd h hNI⟩, fun h => absurd h hNI, hEC⟩)
    obtain ⟨hSafeB, hMonoS, hNew⟩ := unionBoxAssoc_props hv hInM.1 hSafeA hAdd
    refine ⟨hSafeB, fun v hv' => by rw [getBoxAssoc_union_ne _ _ (hInM.2 ▸ Ne.symm (hv' sinp (by simp)))]; exact hPresA v fun x hx => hv' x (by simp [hx]),
      reqEvalMono_trans hMonoA hMonoS, fun x hx inB hinB => (List.mem_append.mp hx).elim (inpsCovered_mono hv hMonoS hDoneIA x · inB hinB)
        (fun hx1 => by
          simp only [List.mem_singleton] at hx1; subst hx1; rw [hfb, Option.some.injEq] at hinB; subst hinB
          exact ⟨fun hint => let ⟨hl, hb, hEqA⟩ := hIntC hint; let ⟨nb, hnb, hs⟩ := hNew hint; ⟨hl, hb, nb, hnb, hEqA ▸ hs⟩, hExtC⟩)⟩
  have ⟨hRq2Safe, hPadPres, hPadMono, hPadNew⟩ : BufMapInv spec (ReqSafe spec sched san) rq2 ∧
      (∀ v, (∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v) → getBoxAssoc rq2 v = getBoxAssoc rq1 v) ∧
      ReqEvalMono spec rq1 rq2 ∧ PadCovered spec sf outBoxes rq2 := by
    rcases hPad with ⟨hNotPad, rfl⟩ | ⟨copyOp, s0, padInp, o, ob, padBuf, hk, hsi, ho, hob, hfbP, hPLen, hPBnd, rfl⟩
    · exact ⟨hRq1Safe, fun _ _ => rfl, fun _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩, fun c _ _ _ _ hck => absurd hck (hNotPad c)⟩
    · have hPM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
      obtain ⟨hSafe2, hMono2, hNew2⟩ := unionBoxAssoc_props hv hPM.1 hRq1Safe
        ⟨hPLen, boxSafe_take (hOutBoxesSafe ob (by rw [hob]; exact List.mem_cons_self)) _, fun _ => hPBnd⟩
      refine ⟨hSafe2, fun v hv' => getBoxAssoc_union_ne _ _ (hPM.2 ▸ Ne.symm (hv' padInp (by simp [hsi]))),
        hMono2, fun _ _ ob' padInp' padBuf' _ _ hob' hgetP hfbP' hint => ?_⟩
      simp only [hob, hsi, List.cons.injEq, and_true, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hob' hgetP
      subst hob'; subst hgetP; rw [hfbP, Option.some.injEq] at hfbP'; subst hfbP'; exact hNew2 hint
  have hRqMono := reqEvalMono_trans hRq1Mono hPadMono
  have hInputNotDone : ∀ sinp ∈ sf.inputs, ∀ fid' ∈ done ++ [fid], ∀ sf',
      sanFuncs.find? (fun x => x.orig.id == fid') = some sf' → ∀ o' ∈ sf'.orig.outputs, o'.buffer ≠ sinp.orig.buffer :=
    fun sinp hsinp fid' hfid' sf' hfsf' o' ho' heq => by
      have ⟨hsf'Mem, hsf'Id⟩ := (findSanFunc?_eq_some_iff hsfr).mp hfsf'
      obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep sf'.orig (hsfr.mem_spec sf' hsf'Mem) sf.orig hfMem
        ⟨sinp.orig, (sanFunc_input_safe hsfr hsfMem hsinp).1, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hsfr.mem_spec sf' hsf'Mem, o', ho', heq⟩⟩
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hfid'
      have hi2Eq : i2 = done.length := Option.some.inj ((hsfId ▸ hi2).symm.trans (idxOf?_eq_some_of_nodup hv.order_nodup (by rw [hSplit]; simp)))
      have hi1Eq : i1 = k := Option.some.inj ((hsf'Id ▸ hi1).symm.trans (idxOf?_eq_some_of_nodup hv.order_nodup
        (by rw [hSplit, show done ++ fid :: rem = (done ++ [fid]) ++ rem by simp, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk])))
      simp only [List.length_append, List.length_singleton] at hk; omega
  exact
    { ext := fun v box hmem => by
        have hvOut : v ∈ spec.outputs := hExtOutMap ▸ List.mem_map.mpr ⟨(v, box), hmem, rfl⟩
        rw [hOut.1 v fun o _ => if h : o.buffer = v then Or.inl (h ▸ hvOut) else Or.inr h]; exact hInv.ext v box hmem
      const := fun b hb cb hcb => by rw [hOut.1 b.sym fun o ho => Or.inr (func_out_not_const hv hfMem ho hb (by simp [hcb]))]; exact hInv.const b hb cb hcb
      rb := hRb2Safe, rq := hRq2Safe
      cov := fun fid' hfid' sf' hfsf' obs hobs => (List.mem_append.mp hfid').elim
        (fun hInD => by
          rw [mapM_option_congr (hRb2PresDoneOut fid' hInD sf' hfsf')] at hobs
          obtain ⟨hI, hP⟩ := hInv.cov fid' hInD sf' hfsf' obs hobs
          exact ⟨inpsCovered_mono hv hRqMono hI, fun c o ob pI pB hk ho hob hgp hfp hint =>
            let ⟨bx, hbx, hs⟩ := hP c o ob pI pB hk ho hob hgp hfp hint
            let ⟨bx', hbx', hs'⟩ := hRqMono pB ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfp).1 hint bx hbx
            ⟨bx', hbx', fun fnEnv env => boxEvalSub_trans (hs fnEnv env) (hs' fnEnv env)⟩⟩)
        (fun hEqF => by
          simp only [List.mem_singleton] at hEqF; subst hEqF; rw [hFindSf, Option.some.injEq] at hfsf'; subst hfsf'
          rw [hOutBoxesOpt, Option.some.injEq] at hobs; subst hobs; exact ⟨inpsCovered_mono hv hPadMono hRq1Done, hPadNew⟩)
      eq := fun fid' hfid' sf' hfsf' o' ho' ho'NotExt b' hfb' => by
        have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ o'.buffer := fun sinp hsinp heq => hInputNotDone sinp hsinp fid' hfid' sf' hfsf' o' ho' heq.symm
        rw [hPadPres o'.buffer hNoIn, hRq1Pres o'.buffer hNoIn]
        rcases List.mem_append.mp hfid' with hInDone | hEqFid
        · rw [hRb2PresDoneOut fid' hInDone sf' hfsf' o' ho']; exact hInv.eq fid' hInDone sf' hfsf' o' ho' ho'NotExt b' hfb'
        · simp only [List.mem_singleton] at hEqFid; subst hEqFid; rw [hFindSf, Option.some.injEq] at hfsf'; subst hfsf'
          obtain ⟨bExpr, hfbE, _, _, hgetRb⟩ := hOut.2 o' ho' ho'NotExt; rw [hfb', Option.some.injEq] at hfbE; subst hfbE; exact hgetRb
      uncon := fun v hvU => by
        have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v := fun sinp hsinp => hvU sf.orig hfMem sinp.orig (sanFunc_input_safe hsfr hsfMem hsinp).1
        rw [hPadPres v hNoIn, hRq1Pres v hNoIn]; exact hInv.uncon v hvU
      unprod := fun b hb hno hnc hfp => by
        rw [hOut.1 b.sym fun o ho => Or.inr fun heq => by have hp := findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hfMem ho; rw [heq, hfp] at hp; simp at hp]
        exact hInv.unprod b hb hno hnc hfp }

end RootBoundsHelpers

/-- Certification of `computeRootBounds`: proves root `scopeBounds_complete`, `rootBounds_extOut`,
    `rootBounds_const`, `rootReqBounds_extOrConst`, and `rootBounds_covers_inputs`. -/
theorem computeRootBounds_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc} {extOutBoxes : List (Var × BoxExpr)}
    {rBounds rReqBounds : List (Var × BoxExpr)}
    (hv : ResolvedValid spec sched)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hExtOutMap : extOutBoxes.map Prod.fst = spec.outputs)
    (hExtOutProps : ∀ v box, (v, box) ∈ extOutBoxes →
      ∃ b, spec.findBuffer? v = some b ∧
        box.length = b.dims.length ∧ isBoundedBox box = true ∧
        BoxSafe (OkVarAtScope spec sched san 0) box)
    (hConstRank : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → b.dims.length = cb.dims.length)
    (hRun : computeRootBounds spec sched sanFuncs extOutBoxes = .ok (rBounds, rReqBounds)) :
    (∀ v box, (v, box) ∈ extOutBoxes → getBoxAssoc rBounds v = some box) ∧
    (∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb →
      getBoxAssoc rBounds b.sym = some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩)) ∧
    (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc rBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san 0) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
    (∀ b ∈ spec.buffers, (b.sym ∈ spec.inputs ∨ b.constant.isSome = true) →
      ∃ reqBox, getBoxAssoc rReqBounds b.sym = some reqBox ∧
        reqBox.length = b.dims.length ∧
        BoxSafe (OkVarAtScope spec sched san 0) reqBox ∧
        (b.sym ∈ spec.inputs → getBoxAssoc rBounds b.sym = some reqBox)) ∧
    (∀ b ∈ spec.buffers,
      b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
      (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
      getBoxAssoc rBounds b.sym = some (List.replicate b.dims.length emptyIntervalExpr)) ∧
    (∀ sf ∈ sanFuncs,
      ∀ outBoxes, sf.orig.outputs.mapM (fun o => getBoxAssoc rBounds o.buffer) = some outBoxes →
        (∀ sinp ∈ sf.inputs, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
          (inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
            rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
            ∀ rootInBox, getBoxAssoc rBounds inBuf.sym = some rootInBox →
              ∀ fnEnv env, BoxEvalSub fnEnv env rawIn rootInBox) ∧
          (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
            o.buffer ∈ spec.outputs →
            rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true)) ∧
        (∀ copyOp o ob padInp padBuf,
          sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
          sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf →
          padBuf.sym ∉ spec.inputs → padBuf.constant.isNone = true →
          ∀ rootPadBox, getBoxAssoc rBounds padBuf.sym = some rootPadBox →
            ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rootPadBox)) := by
  have hExtNd : (extOutBoxes.map Prod.fst).Nodup := hExtOutMap ▸ (List.nodup_append.mp hv.ext_nodup).2.1
  unfold computeRootBounds at hRun
  split_ok hRun : sched.order.foldlM (rootPropagateFunc spec sanFuncs)
      (initConstRootBounds spec.buffers extOutBoxes, []) => ⟨rBounds1, rReq1⟩, hFold
  peel_monad at hRun
  have hInitInv : RootFoldInv spec sched san sanFuncs extOutBoxes [] (initConstRootBounds spec.buffers extOutBoxes, []) :=
    { ext := fun v box hmem => by
        obtain ⟨b, hfb, _⟩ := hExtOutProps v box hmem; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨b', hfb', hnc', _⟩ := hv.outputs_valid v (hExtOutMap ▸ List.mem_map.mpr ⟨(v, box), hmem, rfl⟩)
        rw [hfb, Option.some.injEq] at hfb'; subst hfb'
        rw [← hbM.2, initConstRootBounds_getBoxAssoc hv extOutBoxes hbM.1, Option.isNone_iff_eq_none.mp hnc', hbM.2]; exact getBoxAssoc_of_mem_nodup hExtNd hmem
      const := fun b hb cb hcb => by rw [initConstRootBounds_getBoxAssoc hv extOutBoxes hb, hcb]
      rb := fun b hb box hg => by
        rw [initConstRootBounds_getBoxAssoc hv extOutBoxes hb] at hg
        cases hcb : b.constant with
        | some cb => simp only [hcb, Option.some.injEq] at hg; exact hg ▸ constBox_props hConstRank hb hcb
        | none => simp only [hcb] at hg; obtain ⟨b', hfb', hlen, hbnd, hsf⟩ := hExtOutProps b.sym box (extOut_lookup_mem hExtNd hg)
                  exact (Option.some.inj (hfb'.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))) ▸ ⟨hlen, hsf, hbnd⟩
      rq := by simp [BufMapInv, getBoxAssoc], cov := by simp, eq := by simp, uncon := fun _ _ => rfl
      unprod := fun b hb hno hnc _ => by
        rw [initConstRootBounds_getBoxAssoc hv extOutBoxes hb, Option.isNone_iff_eq_none.mp hnc]
        cases hg : getBoxAssoc extOutBoxes b.sym with
        | none => rfl | some bx => exact absurd (hExtOutMap ▸ List.mem_map.mpr ⟨(b.sym, bx), extOut_lookup_mem hExtNd hg, rfl⟩) hno }
  have hF := foldlM_except_inv (f := rootPropagateFunc spec sanFuncs) (P := RootFoldInv spec sched san sanFuncs extOutBoxes) sched.order _
    (rBounds1, rReq1) hInitInv (fun _ _ _ ⟨_, _⟩ ⟨_, _⟩ hSp hI hSt => rootPropagateFunc_props_step hv hsfr hExtOutMap hSp hI hSt) hFold
  have hRbEq : rBounds = (finalizeRootBounds spec rBounds1 rReq1).1 := (congrArg Prod.fst hRun).symm
  have hRqEq : rReqBounds = (finalizeRootBounds spec rBounds1 rReq1).2 := (congrArg Prod.snd hRun).symm
  have hPresNonIn : ∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → ∀ box, getBoxAssoc rBounds1 b.sym = some box →
      getBoxAssoc rBounds b.sym = some box := fun b hb hni _ hg => hRbEq ▸ finalizeRootBounds_pres_nonIn hv hb hni hg
  have hReqBoxSafe : ∀ b ∈ spec.buffers,
      let rq := (getBoxAssoc rReq1 b.sym).getD (List.replicate b.dims.length emptyIntervalExpr)
      rq.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) rq := fun b hb => by
    cases hq : getBoxAssoc rReq1 b.sym with | none => exact ⟨by simp, boxSafe_replicate_empty _⟩ | some bx => exact ⟨(hF.rq b hb bx hq).1, (hF.rq b hb bx hq).2.1⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro v box hmem; obtain ⟨b, hfb, _⟩ := hExtOutProps v box hmem; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact hbM.2 ▸ hPresNonIn b hbM.1 (fun hi => let ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi
      let ⟨_, _, _, f, hf, o, ho, hob⟩ := hv.outputs_valid b.sym (hbM.2 ▸ hExtOutMap ▸ List.mem_map.mpr ⟨(v, box), hmem, rfl⟩); hNoP f hf o ho hob) box (hbM.2 ▸ hF.ext v box hmem)
  · intro b hb cb hcb; refine hPresNonIn b hb (fun hi => ?_) _ (hF.const b hb cb hcb)
    obtain ⟨b', hfb', hnc', _⟩ := hv.inputs_valid b.sym hi
    have := Option.some.inj (hfb'.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩)); subst this; simp [hcb] at hnc'
  · intro b hb; have hFin := finalizeRootBounds_getBoxAssoc hv rBounds1 rReq1 hb; rw [← hRbEq, ← hRqEq] at hFin
    by_cases hi : b.sym ∈ spec.inputs
    · simp only [hi, ↓reduceIte, Prod.mk.injEq] at hFin; obtain ⟨hl, hs⟩ := hReqBoxSafe b hb; exact ⟨_, hFin.1, hl, hs, fun hni => absurd hi hni⟩
    · cases hc : b.constant with
      | some cb => simp only [hi, hc, Option.isSome_some, ↓reduceIte, Prod.mk.injEq] at hFin
                   have hg := hF.const b hb cb hc; obtain ⟨hl, hs, hbd⟩ := hF.rb b hb _ hg; exact ⟨_, hFin.1.trans hg, hl, hs, fun _ => hbd⟩
      | none => simp only [hi, hc, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at hFin; refine ⟨_, hFin.1, ?_⟩
                cases hg : getBoxAssoc rBounds1 b.sym with
                | none => exact ⟨by simp, boxSafe_replicate_empty _, fun _ => isBoundedBox_emptyReplicate _⟩
                | some bx => obtain ⟨hl, hs, hbd⟩ := hF.rb b hb bx hg; exact ⟨hl, hs, fun _ => hbd⟩
  · intro b hb hor; have hFin := finalizeRootBounds_getBoxAssoc hv rBounds1 rReq1 hb; rw [← hRbEq, ← hRqEq] at hFin; obtain ⟨hl, hs⟩ := hReqBoxSafe b hb
    by_cases hi : b.sym ∈ spec.inputs
    · simp only [hi, ↓reduceIte, Prod.mk.injEq] at hFin; exact ⟨_, hFin.2, hl, hs, fun _ => hFin.1⟩
    · simp only [hi, hor.resolve_left hi, ↓reduceIte, Prod.mk.injEq] at hFin; exact ⟨_, hFin.2, hl, hs, fun h => absurd h hi⟩
  · intro b hb hni hno hnc hUncon; have hFin := congrArg Prod.fst (finalizeRootBounds_getBoxAssoc hv rBounds1 rReq1 hb)
    have hCF : b.constant.isSome = false := by cases hc : b.constant <;> simp [hc] at hnc ⊢
    simp only [hni, hCF, Bool.false_eq_true, ↓reduceIte] at hFin; rw [hRbEq, hFin]
    cases hfp : spec.findProducer? b.sym with
    | none => rw [hF.unprod b hb hno hnc hfp, Option.getD_none]
    | some f =>
      obtain ⟨hfMem, o, ho, hobEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hfp; obtain ⟨sf, hsfFind, hsfOrig⟩ := hsfr.complete f hfMem
      have h1 := hF.eq f.id (hv.order_mem f hfMem) sf hsfFind o (hsfOrig ▸ ho) (hobEq ▸ hno) b ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hobEq.symm⟩)
      rw [hobEq, hF.uncon b.sym hUncon, Option.getD_none] at h1; rw [h1, Option.getD_some]
  · intro sf hsf outBoxes hOutBoxes; have hfMem := hsfr.mem_spec sf hsf; have hFindSf := (findSanFunc?_eq_some_iff hsfr).mpr ⟨hsf, rfl⟩
    have hOutAgree : ∀ o ∈ sf.orig.outputs, getBoxAssoc rBounds o.buffer = getBoxAssoc rBounds1 o.buffer := fun o ho => by
      obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      obtain ⟨ob1, hob1⟩ : ∃ ob1, getBoxAssoc rBounds1 o.buffer = some ob1 :=
        if hoExt : o.buffer ∈ spec.outputs then
          let ⟨⟨v, bx⟩, hvm, hvEq⟩ := List.mem_map.mp (show o.buffer ∈ extOutBoxes.map Prod.fst from hExtOutMap.symm ▸ hoExt); ⟨bx, hvEq ▸ hF.ext v bx hvm⟩
        else ⟨_, hF.eq sf.orig.id (hv.order_mem sf.orig hfMem) sf hFindSf o ho hoExt b hfb⟩
      rw [hob1, ← hbM.2]; exact hPresNonIn b hbM.1 (hbM.2 ▸ func_out_not_in_inputs hv hfMem ho) ob1 (hbM.2 ▸ hob1)
    obtain ⟨hInCov, hPadCov⟩ := hF.cov sf.orig.id (hv.order_mem sf.orig hfMem) sf hFindSf outBoxes (by rw [← mapM_option_congr hOutAgree]; exact hOutBoxes)
    have hRootEqRq : ∀ sinp ∈ sf.inputs, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf → isIntBuf spec inBuf →
        ∀ rqBox rootBox, getBoxAssoc rReq1 inBuf.sym = some rqBox → getBoxAssoc rBounds inBuf.sym = some rootBox → rootBox = rqBox :=
      fun sinp hsinp inBuf hfb ⟨hni, hnc⟩ rqBox rootBox hrq hroot => by
        have hOrigIn := (sanFunc_input_safe hsfr hsf hsinp).1; obtain ⟨inB', hfb', _, _, _, _, hProdOr⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig hOrigIn
        rw [hfb, Option.some.injEq] at hfb'; subst hfb'; have hInM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        have ⟨g, hg, og, hog, hogEq⟩ : ∃ g ∈ spec.funcs, ∃ og ∈ g.outputs, og.buffer = inBuf.sym :=
          hProdOr.elim (fun hi => absurd (hInM.2 ▸ hi) hni) fun h => h.elim (fun hc => by cases hc0 : inBuf.constant <;> simp [hc0] at hnc hc)
            fun ⟨g, hg, og, hog, hob⟩ => ⟨g, hg, og, hog, hob.trans hInM.2.symm⟩
        obtain ⟨sg, hsgFind, hsgOrig⟩ := hsfr.complete g hg
        have hRb1Eq := hF.eq g.id (hv.order_mem g hg) sg hsgFind og (hsgOrig ▸ hog) (hogEq ▸ hInM.2 ▸ hv.outputs_sinks sf.orig hfMem sinp.orig hOrigIn) inBuf (hogEq.symm ▸ hInM.2 ▸ hfb)
        rw [hogEq, hrq, Option.getD_some] at hRb1Eq; exact Option.some.inj (hroot.symm.trans (hPresNonIn inBuf hInM.1 hni rqBox hRb1Eq))
    exact ⟨fun sinp hsinp inBuf hinBuf => let ⟨hIntC, hExtC⟩ := hInCov sinp hsinp inBuf hinBuf
        ⟨fun hni hnc => let ⟨hl, hb, rqBox, hrqBox, hSub⟩ := hIntC ⟨hni, hnc⟩
          ⟨hl, hb, fun rootInBox hRootIn fnEnv env => hRootEqRq sinp hsinp inBuf hinBuf ⟨hni, hnc⟩ rqBox rootInBox hrqBox hRootIn ▸ hSub fnEnv env⟩, hExtC⟩,
      fun copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP rootPadBox hRootPad =>
        let ⟨rqPad, hrqPad, hSub⟩ := hPadCov copyOp o ob padInp padBuf hk ho hob hgetP hfbP ⟨hniP, hncP⟩
        hRootEqRq padInp (List.mem_of_getElem? hgetP) padBuf hfbP ⟨hniP, hncP⟩ rqPad rootPadBox hrqPad hRootPad ▸ hSub⟩

/-! ### Section 2b: Scope-Agreeing Evaluation & Root Monotonicity (`computeRootBounds_mono`) -/

theorem evalPureInterval_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env} {iv : IntervalExpr}
    (hSafe : IntervalSafe (fun v => ρ₁ v = ρ₂ v) iv) :
    evalPureInterval fnEnv ρ₁ iv = evalPureInterval fnEnv ρ₂ iv := by
  unfold evalPureInterval
  rcases h1 : iv.min with _ | e1 <;> rcases h2 : iv.max with _ | e2 <;>
    simp only [bind, Except.bind]
  · simp only [evalPureInt_agreeOn fnEnv e2 (hSafe.2 e2 h2).2.2]
  · simp only [evalPureInt_agreeOn fnEnv e1 (hSafe.1 e1 h1).2.2]
  · simp only [evalPureInt_agreeOn fnEnv e1 (hSafe.1 e1 h1).2.2, evalPureInt_agreeOn fnEnv e2 (hSafe.2 e2 h2).2.2]

theorem boxDimSub_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env} {box : BoxExpr} {conc : Box}
    {okVar : Var → Prop}
    (hSafe : BoxSafe okVar box)
    (hAgree : ∀ v, okVar v → ρ₁ v = ρ₂ v)
    (hSub : BoxDimSub fnEnv ρ₁ box conc) :
    BoxDimSub fnEnv ρ₂ box conc :=
  ⟨hSub.1, fun d siv civ hsiv hciv =>
    evalPureInterval_agreeOn (intervalSafe_mono hAgree (hSafe siv (List.mem_of_getElem? hsiv))) ▸ hSub.2 d siv civ hsiv hciv⟩

theorem evalExprBounds_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env}
    {dimBounds : Var → Option Interval} :
    ∀ {e : Expr}, isPureExpr e = true →
      (∀ v, exprMentionsVar v e = true → ρ₁ v = ρ₂ v) →
      evalExprBounds fnEnv ρ₁ dimBounds e = evalExprBounds fnEnv ρ₂ dimBounds e
  | e, hp, hAgree => by
    unfold evalExprBounds
    by_cases hu : (!exprUsesVarPred (fun v => (dimBounds v).isSome) e) = true
    · simp only [hu, ↓reduceIte, bind, Except.bind, evalPureInt_agreeOn fnEnv e hAgree]
    · simp only [hu, Bool.false_eq_true, ↓reduceIte]
      cases e with
      | var v => dsimp only; cases dimBounds v with | some _ => rfl | none => simp only [bind, Except.bind, evalPureInt_agreeOn fnEnv (.var v) hAgree]
      | binOp op a b =>
        simp only [isPureExpr, Bool.and_eq_true] at hp
        have ha : ∀ v, exprMentionsVar v a = true → ρ₁ v = ρ₂ v := fun v h => hAgree v (by simp [exprMentionsVar, h])
        have hb : ∀ v, exprMentionsVar v b = true → ρ₁ v = ρ₂ v := fun v h => hAgree v (by simp [exprMentionsVar, h])
        cases op with
        | add | sub | min | max | mul => simp only [bind, Except.bind, evalExprBounds_agreeOn hp.1 ha, evalExprBounds_agreeOn hp.2 hb]
        | div => cases b with
          | const c => by_cases hc : c > 0; · simp only [hc, ↓reduceIte, bind, Except.bind, evalExprBounds_agreeOn hp.1 ha]
                       · simp only [hc, ↓reduceIte]
          | _ => rfl
        | mod => cases b <;> rfl
        | _ => rfl
      | select _ t f =>
        simp only [isPureExpr, Bool.and_eq_true] at hp
        simp only [bind, Except.bind, evalExprBounds_agreeOn hp.1.2 (fun v h => hAgree v (by simp [exprMentionsVar, h])),
          evalExprBounds_agreeOn hp.2 (fun v h => hAgree v (by simp [exprMentionsVar, h]))]
      | intrinsic fn args =>
        cases fn with
        | abs =>
          cases args with | nil => rfl | cons a0 rest => cases a0 with | none => rfl | some a => cases rest with | cons _ _ => rfl | nil =>
          simp only [isPureExpr, isPureExprOptList, Bool.and_true] at hp
          simp only [bind, Except.bind, evalExprBounds_agreeOn hp (fun v h => hAgree v (by simp [exprMentionsVar, exprMentionsVarOptList, h]))]
        | _ => rfl
      | _ => rfl
termination_by e => sizeOf e

theorem evalIntervalBounds_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env}
    {dimBounds : Var → Option Interval} {iv : IntervalExpr}
    (hSafe : IntervalSafe (fun v => ρ₁ v = ρ₂ v) iv) :
    evalIntervalBounds fnEnv ρ₁ dimBounds iv = evalIntervalBounds fnEnv ρ₂ dimBounds iv := by
  unfold evalIntervalBounds
  rcases h1 : iv.min with _ | e1 <;> rcases h2 : iv.max with _ | e2 <;>
    simp only [bind, Except.bind]
  · simp only [evalExprBounds_agreeOn (hSafe.2 e2 h2).1 (hSafe.2 e2 h2).2.2]
  · simp only [evalExprBounds_agreeOn (hSafe.1 e1 h1).1 (hSafe.1 e1 h1).2.2]
  · simp only [evalExprBounds_agreeOn (hSafe.1 e1 h1).1 (hSafe.1 e1 h1).2.2, evalExprBounds_agreeOn (hSafe.2 e2 h2).1 (hSafe.2 e2 h2).2.2]

theorem evalFuncInputBounds_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env}
    {f : Func} {inp : FuncInput} {concOutBoxes : List Box}
    (hB : BoxSafe (fun v => ρ₁ v = ρ₂ v) inp.bounds)
    (hIC : BoxSafe (fun v => ρ₁ v = ρ₂ v) inp.inputCrop) :
    evalFuncInputBounds fnEnv ρ₁ f inp concOutBoxes =
    evalFuncInputBounds fnEnv ρ₂ f inp concOutBoxes := by
  unfold evalFuncInputBounds; apply list_mapM_except_eq_of_getElem? rfl
  intro i ⟨iv, d⟩ p2 hp1 hp2; rw [hp1, Option.some.injEq] at hp2; subst hp2
  have hivMem : iv ∈ inp.bounds := by
    simp only [List.getElem?_zipIdx] at hp1
    cases h : inp.bounds[i]? with | none => simp [h] at hp1 | some x => simp [h] at hp1; exact hp1.1 ▸ List.mem_of_getElem? h
  simp only [bind, Except.bind, evalIntervalBounds_agreeOn (hB iv hivMem)]
  cases evalIntervalBounds fnEnv ρ₂ (collectOutputDimBounds f inp.outputSlice concOutBoxes) iv with
  | error _ => rfl
  | ok _ => dsimp only; cases hic : inp.inputCrop[d]? with
    | none => rfl | some ic => dsimp only; split <;> [exact evalInputCrop_congr (evalPureInterval_agreeOn (hIC ic (List.mem_of_getElem? hic))); rfl]

/-- Shared scope-parametric monotonicity helper for `computeInputBounds` against `reqBox`!
    Works at BOTH root (`curEnv = sanEnv`) and inside any loop (`curEnv` agreeing with `sanEnv`
    on `OkVarAtScope ... 0`). -/
theorem computeInputBounds_dimSub_reqBox {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hEv : SanFuncsEvalEq fnEnv san rootEnv sanEnv sanFuncs)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    (hInit : san.initVarId = sched.nextVarId)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope spec sched san 0 v → curEnv v = sanEnv v)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    {sf : SanitizedFunc} (hsf : sf ∈ sanFuncs)
    {outBoxes : List BoxExpr}
    (hLenOB : outBoxes.length = sf.orig.outputs.length)
    (hOBProps : ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr),
      sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
      BoxSafe (fun _ => True) ob ∧ isBoundedBox ob = true ∧ BoxDimSub fnEnv curEnv ob (reqBox o.buffer))
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs) :
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
    ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
      rawIn[d]? = some siv → (reqBox sinp.orig.buffer)[d]? = some civ →
      ∃ oi, evalPureInterval fnEnv curEnv siv = .ok oi ∧
        OptIntervalSubset oi (some civ.min, some civ.max) := by
  obtain ⟨idx, hIdx, hGetIdx⟩ := List.getElem_of_mem hsinp; have hIdxO : idx < sf.orig.inputs.length := hsfr.inputs_len sf hsf ▸ hIdx
  have hGetS : sf.inputs[idx]? = some sinp := by rw [List.getElem?_eq_getElem hIdx, hGetIdx]
  have hGetO : sf.orig.inputs[idx]? = some sf.orig.inputs[idx] := List.getElem?_eq_getElem hIdxO
  obtain ⟨hOrig, hLenB, hLenIC, hLenOS, hShapeOS, hICSafe, hBSafe⟩ := hsfr.inputs_safe sf hsf idx sinp sf.orig.inputs[idx] hGetS hGetO
  obtain ⟨concInBox, hConcRoot, hConcSub⟩ := hReq.backward_closed sf.orig (hsfr.mem_spec sf hsf) sinp.orig (hOrig ▸ List.getElem_mem hIdxO)
  have hConcCur : evalFuncInputBounds fnEnv curEnv sf.toFunc sinp.toFuncInput (sf.orig.outputs.map fun o => reqBox o.buffer) = .ok concInBox := by
    rw [evalFuncInputBounds_agreeOn (ρ₂ := sanEnv) (fun iv hiv => intervalSafe_mono hAgree0 (hBSafe iv hiv)) (fun iv hiv => intervalSafe_mono hAgree0 (hICSafe iv hiv))]
    exact evalFuncInputBounds_sanitized_eq hv hExt hInit hSound (hsfr.mem_spec sf hsf) (hOrig ▸ hLenB) (hOrig ▸ hLenIC) (hOrig ▸ hLenOS) (hOrig ▸ hShapeOS)
      (fun d icS icO h1 h2 => hEv.inputCrop_eq sf hsf idx sinp _ hGetS hGetO d icS icO h1 (hOrig ▸ h2))
      (fun hSOut hDL d ivS ivO h1 h2 => hEv.bounds_eq sf hsf idx sinp _ hGetS hGetO hSOut hDL d ivS ivO h1 (hOrig ▸ h2)) hConcRoot
  refine computeInputBounds_mono (concOutBoxes := sf.orig.outputs.map fun o => reqBox o.buffer) (by simp [hLenOB])
    (fun ob hob => let ⟨j, hj, hgj⟩ := List.getElem_of_mem hob
      (hOBProps j sf.orig.outputs[j] ob (List.getElem?_eq_getElem (hLenOB ▸ hj)) (by rw [List.getElem?_eq_getElem hj, hgj])).1)
    (fun j sb cb hsb hcb => by
      have hjO : j < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp hcb).1; simpa using this
      simp only [List.getElem?_map, List.getElem?_eq_getElem hjO, Option.map_some, Option.some.injEq] at hcb; subst hcb
      obtain ⟨_, hBnd, hSub⟩ := hOBProps j sf.orig.outputs[j] sb (List.getElem?_eq_getElem hjO) hsb
      exact ⟨hSub.1, boxDimSub_bounded_eval hBnd hSub⟩)
    (fun iv hiv => let ⟨a, b⟩ := hBSafe iv hiv; ⟨fun e he => ⟨(a e he).1, (a e he).2.1⟩, fun e he => ⟨(b e he).1, (b e he).2.1⟩⟩)
    (boxSafe_true_of_okVar hICSafe) hConcCur hConcSub

section RootMonoHelpers

variable {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
  {sanFuncs : List SanitizedFunc} {fnEnv : PureExprEnv} {rootEnv sanEnv : Env} {reqBox : Var → Box}

private abbrev MonoRb (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer) (fnEnv : PureExprEnv)
    (sanEnv : Env) (reqBox : Var → Box) (b : BufferExpr) (box : BoxExpr) : Prop :=
  b.constant.isNone = true → BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true ∧ BoxDimSub fnEnv sanEnv box (reqBox b.sym)
private abbrev MonoRq (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer) (fnEnv : PureExprEnv)
    (sanEnv : Env) (reqBox : Var → Box) (b : BufferExpr) (box : BoxExpr) : Prop :=
  BoxSafe (OkVarAtScope spec sched san 0) box ∧ BoxDimSub fnEnv sanEnv box (reqBox b.sym)
private theorem monoRq_union (hv : ResolvedValid spec sched) {rq : List (Var × BoxExpr)} {b : BufferExpr} {box : BoxExpr}
    (hRq : BufMapInv spec (MonoRq spec sched san fnEnv sanEnv reqBox) rq) (hb : b ∈ spec.buffers)
    (hAdd : MonoRq spec sched san fnEnv sanEnv reqBox b box) :
    BufMapInv spec (MonoRq spec sched san fnEnv sanEnv reqBox) (unionBoxAssoc rq b.sym box) :=
  bufMapInv_union hv hRq hb hAdd fun _ ⟨hPS, hPD⟩ =>
    ⟨boxUnion_safe hPS hAdd.1, boxDimSub_boxUnion (boxSafe_true_of_okVar hPS) (boxSafe_true_of_okVar hAdd.1) hPD hAdd.2⟩

private theorem rootPropagateFunc_mono_step (hv : ResolvedValid spec sched)
    (hsfr : SanFuncsReady spec sched san sanFuncs) (hEv : SanFuncsEvalEq fnEnv san rootEnv sanEnv sanFuncs)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs) (hInit : san.initVarId = sched.nextVarId)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv) (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    {rb0 rq0 rb2 rq2 : List (Var × BoxExpr)} {fid : FuncId}
    (hRb0 : BufMapInv spec (MonoRb spec sched san fnEnv sanEnv reqBox) rb0)
    (hRq0 : BufMapInv spec (MonoRq spec sched san fnEnv sanEnv reqBox) rq0)
    (hStep : rootPropagateFunc spec sanFuncs (rb0, rq0) fid = .ok (rb2, rq2)) :
    BufMapInv spec (MonoRb spec sched san fnEnv sanEnv reqBox) rb2 ∧
    BufMapInv spec (MonoRq spec sched san fnEnv sanEnv reqBox) rq2 := by
  have hRootLt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  obtain ⟨sf, outBoxes, rq1, hFindSf, hOut, hOutBoxesOpt, hInFold, hPad⟩ := rootPropagateFunc_elim hv hsfr hStep
  have hsfMem := List.mem_of_find?_eq_some hFindSf; have hfMem := hsfr.mem_spec sf hsfMem
  have hRb2 := rb2_bufMapInv hv hOut hRb0 fun o _ _ bExpr hfb _ hbnd _ => by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    cases hrq : getBoxAssoc rq0 o.buffer with
    | none => simp only [hrq, Option.getD_none] at hbnd ⊢; exact ⟨boxSafe_replicate_empty _, hbnd, hReq.ranks bExpr hbM.1 ▸ boxDimSub_emptyReplicate ..⟩
    | some bx => simp only [hrq, Option.getD_some] at hbnd ⊢; exact ⟨(hRq0 bExpr hbM.1 bx (hbM.2 ▸ hrq)).1, hbnd, (hRq0 bExpr hbM.1 bx (hbM.2 ▸ hrq)).2⟩
  have hLenOB := (mapM_option_getElem hOutBoxesOpt).1
  have hOBFull : ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr), sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
      BoxSafe (OkVarAtScope spec sched san 0) ob ∧ isBoundedBox ob = true ∧ BoxDimSub fnEnv sanEnv ob (reqBox o.buffer) := fun j o ob hgo hgob =>
    let ⟨b, hb, hbs, _, hnc, hget⟩ := outBoxes_buf_get hv hfMem hOutBoxesOpt hgo hgob
    let ⟨hS, hB, hD⟩ := hRb2 b hb ob hget hnc; ⟨hS, hB, hbs ▸ hD⟩
  have hRq1 : BufMapInv spec (MonoRq spec sched san fnEnv sanEnv reqBox) rq1 := by
    refine hInFold (fun _ rq => BufMapInv spec (MonoRq spec sched san fnEnv sanEnv reqBox) rq) hRq0 ?_
    rintro _ sinp _ rqA rqB hSp hA ⟨inBuf, hfb, hCase⟩
    have hsinpMem : sinp ∈ sf.inputs := by rw [hSp]; simp
    have hInM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hRawSafe := computeInputBounds_safe_at_scope hv hsfr hRootLt hsfMem hsinpMem fun ob hob =>
      let ⟨j, hj, hgj⟩ := List.getElem_of_mem hob
      (hOBFull j sf.orig.outputs[j] ob (List.getElem?_eq_getElem (hLenOB ▸ hj)) (by rw [List.getElem?_eq_getElem hj, hgj])).1
    have hRawDimSub := computeInputBounds_dimSub_reqBox hv hsfr hEv hExt hInit hSound (fun _ _ => rfl) hReq hsfMem hLenOB
      (fun j o ob h1 h2 => let ⟨hS, hB, hD⟩ := hOBFull j o ob h1 h2; ⟨boxSafe_true_of_okVar hS, hB, hD⟩) hsinpMem
    rcases hCase with ⟨_, hLen, _, rfl⟩ | ⟨_, _, rfl⟩
    · exact monoRq_union hv hA hInM.1 ⟨hRawSafe, ⟨by rw [hLen, hReq.ranks inBuf hInM.1], hInM.2 ▸ hRawDimSub⟩⟩
    · have hRawLenLe : (rawInBox sf sinp outBoxes).length ≤ (reqBox inBuf.sym).length := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinpMem; have hkO : k < sf.orig.inputs.length := hsfr.inputs_len sf hsfMem ▸ hk
        obtain ⟨hOrig, hLenB, _⟩ := hsfr.inputs_safe sf hsfMem k sinp sf.orig.inputs[k] (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
        obtain ⟨b', hfb', hLeB, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig (hOrig ▸ List.getElem_mem hkO)
        rw [hfb, Option.some.injEq] at hfb'; subst hfb'; rw [hReq.ranks inBuf hInM.1]
        have : (rawInBox sf sinp outBoxes).length = sinp.bounds.length := by simp [rawInBox, computeInputBounds, SanitizedFuncInput.toFuncInput]
        rw [← hOrig] at hLenB; omega
      exact monoRq_union hv hA hInM.1 ⟨boxSafe_padBoxEmpty hRawSafe, hReq.ranks inBuf hInM.1 ▸ boxDimSub_padBoxEmpty hRawLenLe (hInM.2 ▸ hRawDimSub)⟩
  refine ⟨hRb2, ?_⟩
  rcases hPad with ⟨_, rfl⟩ | ⟨copyOp, s0, padInp, o, ob, padBuf, hk, hsi, ho, hob, hfbP, hPLen, _, rfl⟩
  · exact hRq1
  · have hPM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
    obtain ⟨hObSafe, _, hObSub⟩ := hOBFull 0 o ob (by rw [ho]; rfl) (by rw [hob]; rfl)
    have hlt1 : 1 < sf.orig.inputs.length := by rw [← hsfr.inputs_len sf hsfMem, hsi]; simp
    have hOrigPadGet : sf.orig.inputs[1]? = some padInp.orig :=
      (hsfr.inputs_safe sf hsfMem 1 padInp sf.orig.inputs[1] (by rw [hsi]; rfl) (List.getElem?_eq_getElem hlt1)).1 ▸ List.getElem?_eq_getElem hlt1
    exact monoRq_union hv hRq1 hPM.1 ⟨boxSafe_take hObSafe _, ⟨by rw [hPLen, hReq.ranks padBuf hPM.1], fun d siv civ hsiv hciv => by
      rw [List.getElem?_take_of_lt (by have := (List.getElem?_eq_some_iff.mp hsiv).1; omega)] at hsiv
      have hdLt : d < (reqBox o.buffer).length := hObSub.1 ▸ (List.getElem?_eq_some_iff.mp hsiv).1
      obtain ⟨oi, hoiEval, hoiSub⟩ := hObSub.2 d siv (reqBox o.buffer)[d] hsiv (List.getElem?_eq_getElem hdLt)
      exact ⟨oi, hoiEval, optIntervalSubset_trans hoiSub (hReq.padded_cov sf.orig hfMem copyOp hk o (by rw [ho]; simp)
        padInp.orig hOrigPadGet d (reqBox o.buffer)[d] civ (List.getElem?_eq_getElem hdLt) (hPM.2 ▸ hciv))⟩⟩⟩

end RootMonoHelpers

/-- Monotonicity of `computeRootBounds` against any concrete `ReqBoxValid` witness:
    - Every non-constant buffer's root bounds satisfy `BoxDimSub` against `reqBox`.
    - Every external input or constant buffer's `rootReqBounds` satisfies `BoxDimSub` against `reqBox`.
    - Every func input's `rawIn` satisfies dimension-wise monotonicity against `reqBox`. -/
theorem computeRootBounds_mono {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc} {extOutBoxes : List (Var × BoxExpr)}
    {rBounds rReqBounds : List (Var × BoxExpr)}
    {fnEnv : PureExprEnv} {rootEnv sanEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hEv : SanFuncsEvalEq fnEnv san rootEnv sanEnv sanFuncs)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    (hInit : san.initVarId = sched.nextVarId)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hExtOutMap : extOutBoxes.map Prod.fst = spec.outputs)
    (hExtOutProps : ∀ v box, (v, box) ∈ extOutBoxes →
      ∃ b, spec.findBuffer? v = some b ∧
        box.length = b.dims.length ∧ isBoundedBox box = true ∧
        BoxSafe (OkVarAtScope spec sched san 0) box)
    (hExtOutEval : ∀ v box, (v, box) ∈ extOutBoxes → ∀ b, spec.findBuffer? v = some b →
      ∃ ob, rootEnv.lookupBuf v = some ob ∧
        evalPureBox fnEnv sanEnv box =
          .ok ((List.range b.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max)))
    (hConstRank : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → b.dims.length = cb.dims.length)
    (hRun : computeRootBounds spec sched sanFuncs extOutBoxes = .ok (rBounds, rReqBounds)) :
    (∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc rBounds b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym)) ∧
    (∀ b ∈ spec.buffers, (b.sym ∈ spec.inputs ∨ b.constant.isSome = true) →
      ∀ rqBox, getBoxAssoc rReqBounds b.sym = some rqBox → BoxDimSub fnEnv sanEnv rqBox (reqBox b.sym)) ∧
    (∀ sf ∈ sanFuncs,
      ∀ outBoxes, sf.orig.outputs.mapM (fun o => getBoxAssoc rBounds o.buffer) = some outBoxes →
        ∀ sinp ∈ sf.inputs,
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
          ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
            rawIn[d]? = some siv → (reqBox sinp.orig.buffer)[d]? = some civ →
            ∃ oi, evalPureInterval fnEnv sanEnv siv = .ok oi ∧
              OptIntervalSubset oi (some civ.min, some civ.max)) := by
  have hProps := computeRootBounds_props hv hsfr hExtOutMap hExtOutProps hConstRank hRun
  have hExtNd : (extOutBoxes.map Prod.fst).Nodup := hExtOutMap ▸ (List.nodup_append.mp hv.ext_nodup).2.1
  unfold computeRootBounds at hRun
  split_ok hRun : sched.order.foldlM (rootPropagateFunc spec sanFuncs)
      (initConstRootBounds spec.buffers extOutBoxes, []) => ⟨rBounds1, rReq1⟩, hFold
  peel_monad at hRun
  have hInitMono : BufMapInv spec (MonoRb spec sched san fnEnv sanEnv reqBox) (initConstRootBounds spec.buffers extOutBoxes) := fun b hb box hget hnc => by
    rw [initConstRootBounds_getBoxAssoc hv extOutBoxes hb, Option.isNone_iff_eq_none.mp hnc] at hget
    have hpMem := extOut_lookup_mem hExtNd hget; have hfbB := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩
    obtain ⟨b', hfb', hlen, hbnd, hsf⟩ := hExtOutProps b.sym box hpMem; rw [hfbB, Option.some.injEq] at hfb'; subst hfb'
    obtain ⟨ob, hobLookup, hEvalBox⟩ := hExtOutEval b.sym box hpMem b hfbB
    refine ⟨hsf, hbnd, by rw [hlen, hReq.ranks b hb], fun d siv civ hsiv hciv => ?_⟩
    obtain ⟨oi, hoiGet, hoiEval⟩ := (mapM_ok_iff_getElem hEvalBox).2 d siv hsiv
    simp only [List.getElem?_map, List.getElem?_range (hlen ▸ (List.getElem?_eq_some_iff.mp hsiv).1), Option.map_some, Option.some.injEq] at hoiGet
    exact ⟨_, hoiGet ▸ hoiEval, hReq.extOut_cov b.sym (hExtOutMap ▸ List.mem_map.mpr ⟨(b.sym, box), hpMem, rfl⟩) ob hobLookup d civ hciv⟩
  obtain ⟨hRb1M, hRq1M⟩ := foldlM_except_inv (f := rootPropagateFunc spec sanFuncs)
    (P := fun _ st => BufMapInv spec (MonoRb spec sched san fnEnv sanEnv reqBox) st.1 ∧ BufMapInv spec (MonoRq spec sched san fnEnv sanEnv reqBox) st.2)
    sched.order _ (rBounds1, rReq1) ⟨hInitMono, by simp [BufMapInv, getBoxAssoc]⟩
    (fun _ _ _ ⟨_, _⟩ ⟨_, _⟩ _ ⟨hRb, hRq⟩ hSt => rootPropagateFunc_mono_step hv hsfr hEv hExt hInit hSound hReq hRb hRq hSt) hFold
  have hRbEq : rBounds = (finalizeRootBounds spec rBounds1 rReq1).1 := (congrArg Prod.fst hRun).symm
  have hRqEq : rReqBounds = (finalizeRootBounds spec rBounds1 rReq1).2 := (congrArg Prod.snd hRun).symm
  have hGetDSub : ∀ b ∈ spec.buffers, ∀ m, (∀ bx, m = some bx → BoxDimSub fnEnv sanEnv bx (reqBox b.sym)) →
      BoxDimSub fnEnv sanEnv (m.getD (List.replicate b.dims.length emptyIntervalExpr)) (reqBox b.sym) := fun b hb m hm => by
    cases m with | none => exact hReq.ranks b hb ▸ boxDimSub_emptyReplicate .. | some bx => exact hm bx rfl
  have hRbSub : ∀ b ∈ spec.buffers, b.constant.isNone = true → ∀ box, getBoxAssoc rBounds b.sym = some box →
      BoxDimSub fnEnv sanEnv box (reqBox b.sym) := fun b hb hnc box hg => by
    have hFin := congrArg Prod.fst (finalizeRootBounds_getBoxAssoc hv rBounds1 rReq1 hb); rw [← hRbEq, hg] at hFin
    by_cases hi : b.sym ∈ spec.inputs
    · simp only [hi, ↓reduceIte, Option.some.injEq] at hFin; exact hFin ▸ hGetDSub b hb _ fun bx hbx => (hRq1M b hb bx hbx).2
    · have hCF : b.constant.isSome = false := by cases hc : b.constant <;> simp [hc] at hnc ⊢
      simp only [hi, hCF, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hFin
      exact hFin ▸ hGetDSub b hb _ fun bx hbx => (hRb1M b hb bx hbx hnc).2.2
  refine ⟨hRbSub, fun b hb hor rqBox hg => ?_, fun sf hsf outBoxes hMapOB sinp hsinp => ?_⟩
  · have hFin := congrArg Prod.snd (finalizeRootBounds_getBoxAssoc hv rBounds1 rReq1 hb); rw [← hRqEq, hg] at hFin
    have hEq : rqBox = (getBoxAssoc rReq1 b.sym).getD (List.replicate b.dims.length emptyIntervalExpr) := by
      by_cases hi : b.sym ∈ spec.inputs
      · simp only [hi, ↓reduceIte, Option.some.injEq] at hFin; exact hFin
      · simp only [hi, hor.resolve_left hi, ↓reduceIte, Option.some.injEq] at hFin; exact hFin
    exact hEq ▸ hGetDSub b hb _ fun bx hbx => (hRq1M b hb bx hbx).2
  · exact computeInputBounds_dimSub_reqBox hv hsfr hEv hExt hInit hSound (fun _ _ => rfl) hReq hsf (mapM_option_getElem hMapOB).1
      (fun j o ob hgo hgob => by
        obtain ⟨b, hb, hbs, hni, hnc, hgetB⟩ := outBoxes_buf_get hv (hsfr.mem_spec sf hsf) hMapOB hgo hgob
        obtain ⟨box', hbox', _, hSf', hBnd'⟩ := hProps.2.2.1 b hb; rw [hgetB, Option.some.injEq] at hbox'; subst hbox'
        exact ⟨boxSafe_true_of_okVar hSf', hBnd' hni, hbs ▸ hRbSub b hb hnc ob hgetB⟩) hsinp

end Slinky.Builder
