/-
Sanitization and scalar hoisting verification lemmas for Stage 2.
-/

module

public import Slinky.Builder.Analyze.Valid
public import Slinky.Builder.Bounds

@[expose] public section

namespace Slinky.Builder

/-! ### Private Sanitization Invariant Combinators -/

private abbrev SanPureOk (base : Nat) (sL sR : Sanitizer) (p nb : Bool) (m : Var → Bool) : Prop :=
  p = true ∧ nb = true ∧ ∀ v, m v = true →
    v.id < sR.nextVarId ∧ v ∉ sL.externalSyms ∧ (v.id < base ∨ ∃ rhs, (v, rhs) ∈ sR.replacements)
private abbrev SanBoxOk (base : Nat) (sL sR : Sanitizer) (box : BoxExpr) : Prop :=
  ∀ iv ∈ box, (∀ e, iv.min = some e → SanPureOk base sL sR (isPureExpr e) (exprHasNoBufField e) (exprMentionsVar · e)) ∧
              (∀ e, iv.max = some e → SanPureOk base sL sR (isPureExpr e) (exprHasNoBufField e) (exprMentionsVar · e))
private abbrev BoxVarsLt (n : Nat) (box : BoxExpr) : Prop :=
  ∀ iv ∈ box, (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < n) ∧
              (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < n)
private abbrev SanInpShape (base : Nat) (outDims : List Var) (sL sR : Sanitizer) (P1 P2 P3 P4 P5 P6 : Prop)
    (b1 b2 b3 : BoxExpr) (p nb : Bool) (m : Var → Bool) (Q1 Q2 : PureExprEnv → Sanitizer → Env → Env → Env → Prop)
    (Q3 : PureExprEnv → Sanitizer → Env → Env → Env → (Var → Option Interval) → Prop) : Prop :=
  P1 ∧ P2 ∧ P3 ∧ P4 ∧ P5 ∧ P6 ∧ SanBoxOk base sL sR b1 ∧ SanBoxOk base sL sR b2 ∧ SanBoxOk base sL sR b3 ∧ SanPureOk base sL sR p nb m ∧
  (∀ {fnEnv sanFull rootEnv sanEnv curEnv}, sR.Extends sanFull → Q1 fnEnv sanFull rootEnv sanEnv curEnv) ∧
  (∀ {fnEnv sanFull rootEnv sanEnv curEnv}, sR.Extends sanFull → Q2 fnEnv sanFull rootEnv sanEnv curEnv) ∧
  (∀ {fnEnv sanFull rootEnv sanEnv curEnv dimBounds}, sR.Extends sanFull → sanFull.EnvSoundAt fnEnv outDims rootEnv sanEnv curEnv →
    (∀ v, (dimBounds v).isSome = true → v ∈ outDims ∧ v.id < sL.initVarId ∧ v ∉ sL.externalSyms) → Q3 fnEnv sanFull rootEnv sanEnv curEnv dimBounds)

section
variable {base : Nat} {s₀ sL sR s₁ : Sanitizer}
private theorem base_le_init {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    (hv : ResolvedValid spec sched) (hInit : san.initVarId = sched.nextVarId) : sched.baseVarId ≤ san.initVarId := by
  rw [hInit, hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
private theorem boxVarsLt_mono {m n : Nat} {box : BoxExpr} (hle : m ≤ n) (h : BoxVarsLt m box) : BoxVarsLt n box :=
  fun iv hiv => ⟨fun e he v hv => Nat.lt_of_lt_of_le ((h iv hiv).1 e he v hv) hle, fun e he v hv => Nat.lt_of_lt_of_le ((h iv hiv).2 e he v hv) hle⟩
private theorem boxVarsLt_of_le {spec : PipelineSpec} {sched : ResolvedSchedule} {f : Func} {box : BoxExpr}
    (hv : ResolvedValid spec sched) (hf : f ∈ spec.funcs)
    (h : ∀ iv ∈ box, (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
                     (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f)) : BoxVarsLt sched.baseVarId box :=
  have hfLe := mem_funcs_le_specMaxVarId hf
  fun iv hiv => ⟨fun e he v hvm => by have := Nat.le_trans ((h iv hiv).1 e he v hvm) hfLe; rw [hv.baseVarId_eq]; omega,
                 fun e he v hvm => by have := Nat.le_trans ((h iv hiv).2 e he v hvm) hfLe; rw [hv.baseVarId_eq]; omega⟩
private theorem sanPureOk_mono {p nb : Bool} {m : Var → Bool} (hL : s₀.Extends sL) (hR : sR.Extends s₁)
    (h : SanPureOk base sL sR p nb m) : SanPureOk base s₀ s₁ p nb m :=
  ⟨h.1, h.2.1, fun _ hv => let ⟨hlt, hne, hs⟩ := h.2.2 _ hv
    ⟨Nat.lt_of_lt_of_le hlt hR.next_le, hL.ext_eq ▸ hne, hs.imp id fun ⟨r, hr⟩ => ⟨r, hR.repl_sub _ hr⟩⟩⟩
private theorem sanBoxOk_mono {box : BoxExpr} (hL : s₀.Extends sL) (hR : sR.Extends s₁)
    (h : SanBoxOk base sL sR box) : SanBoxOk base s₀ s₁ box :=
  fun iv hiv => ⟨fun e he => sanPureOk_mono hL hR ((h iv hiv).1 e he), fun e he => sanPureOk_mono hL hR ((h iv hiv).2 e he)⟩
private theorem sanPureOk_of_step {p' nb' : Bool} {m m' : Var → Bool} (hp : p' = true) (hnb : nb' = true)
    (hOrig : ∀ v, m v = true → v.id < base)
    (hStep : ∀ v, m' v = true → v.id < sR.nextVarId ∧ v ∉ sL.externalSyms ∧
      ((v.id < sL.initVarId ∧ m v = true) ∨ ∃ rhs, (v, rhs) ∈ sR.replacements)) : SanPureOk base sL sR p' nb' m' :=
  ⟨hp, hnb, fun v hv => let ⟨hlt, hne, hs⟩ := hStep v hv; ⟨hlt, hne, hs.imp (fun h => hOrig v h.2) id⟩⟩
private theorem sanInp_mono {P1 P2 P3 P4 P5 P6 : Prop} {b1 b2 b3 : BoxExpr} {p nb : Bool} {m : Var → Bool}
    {Q1 Q2 : PureExprEnv → Sanitizer → Env → Env → Env → Prop} {Q3 : PureExprEnv → Sanitizer → Env → Env → Env → (Var → Option Interval) → Prop}
    {outDims : List Var} (hL : s₀.Extends sL) (hR : sR.Extends s₁)
    (h : SanInpShape base outDims sL sR P1 P2 P3 P4 P5 P6 b1 b2 b3 p nb m Q1 Q2 Q3) :
    SanInpShape base outDims s₀ s₁ P1 P2 P3 P4 P5 P6 b1 b2 b3 p nb m Q1 Q2 Q3 :=
  let ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13⟩ := h
  ⟨p1, p2, p3, p4, p5, p6, sanBoxOk_mono hL hR p7, sanBoxOk_mono hL hR p8, sanBoxOk_mono hL hR p9, sanPureOk_mono hL hR p10,
    fun hE => p11 (hR.trans hE), fun hE => p12 (hR.trans hE), fun hE hS hD => p13 (hR.trans hE) hS fun v hv => by rw [hL.init_eq, hL.ext_eq]; exact hD v hv⟩
private theorem sanitizeOptExpr_isSome {locals : List Var} {o o' : Option Expr}
    (h : sanitizeOptExpr sL locals o = .ok (o', sR)) : o'.isSome = o.isSome := by
  cases o <;> simp only [sanitizeOptExpr] at h <;> peel_monad at h <;> [rw [← h.1]; (rcases h with ⟨⟨_, _⟩, _, rfl, _⟩; rfl)]
private theorem sanitizeOptExpr_extra {locs : List Var} {o o' : Option Expr} (hwf : sL.WellFormed) (hBL : base ≤ sL.initVarId)
    (hoV : ∀ e, o = some e → ∀ v, exprMentionsVar v e = true → v.id < base) (ho : sanitizeOptExpr sL locs o = .ok (o', sR)) :
    sR.WellFormed ∧ sL.Extends sR ∧ (∀ e, o = some e → isPureExpr e = true) ∧
    (∀ e', o' = some e' → SanPureOk base sL sR (isPureExpr e') (exprHasNoBufField e') (exprMentionsVar · e')) := by
  cases o with
  | none => simp only [sanitizeOptExpr] at ho; peel_monad at ho; rcases ho with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, by simp, by simp⟩
  | some e =>
    simp only [sanitizeOptExpr] at ho; peel_monad at ho; rcases ho with ⟨⟨_, _⟩, he, rfl, rfl⟩; dsimp only at *
    obtain ⟨hwf₁, hext₁, hpO, hp', hvs⟩ := sanitizeExpr_props e hwf (fun v hv => Nat.lt_of_lt_of_le (hoV e rfl v hv) hBL) he
    exact ⟨hwf₁, hext₁, fun _ h => by cases h; exact hpO, fun _ h => by cases h; exact sanPureOk_of_step hp' (sanitizeExpr_noBufField e he) (hoV e rfl) hvs⟩
end

private theorem sanitizeBox_extra {base : Nat} {locs : List Var} :
    ∀ {s₀ s₁ : Sanitizer} {box box' : BoxExpr}, s₀.WellFormed → base ≤ s₀.initVarId → BoxVarsLt base box →
      sanitizeBox s₀ locs box = .ok (box', s₁) → s₁.WellFormed ∧ s₀.Extends s₁ ∧ box'.length = box.length ∧
      (∀ iv ∈ box, (∀ e, iv.min = some e → isPureExpr e = true) ∧ (∀ e, iv.max = some e → isPureExpr e = true)) ∧ SanBoxOk base s₀ s₁ box'
  | _, _, [], _, hwf, _, _, hb => by simp only [sanitizeBox] at hb; peel_monad at hb; rcases hb with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, by simp, fun _ h => by simp at h⟩
  | _, _, iv :: rest, _, hwf, hBL, hVars, hb => by
    simp only [sanitizeBox, sanitizeInterval] at hb; peel_monad at hb; rcases hb with ⟨⟨_, _⟩, ⟨⟨_, _⟩, hm, ⟨_, _⟩, hM, rfl, rfl⟩, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
    obtain ⟨hwfM, hextM, hloO, hlo⟩ := sanitizeOptExpr_extra hwf hBL (hVars iv List.mem_cons_self).1 hm
    obtain ⟨hwfA, hextA, hhiO, hhi⟩ := sanitizeOptExpr_extra hwfM (hextM.init_eq.symm ▸ hBL) (hVars iv List.mem_cons_self).2 hM
    have hext1 := hextM.trans hextA
    obtain ⟨hwfB, hextB, hlenR, hrestO, hrestP⟩ := sanitizeBox_extra hwfA (hext1.init_eq.symm ▸ hBL) (fun j hj => hVars j (.tail _ hj)) h2
    exact ⟨hwfB, hext1.trans hextB, by simp [hlenR], fun j hj => (List.mem_cons.mp hj).elim (· ▸ ⟨hloO, hhiO⟩) (hrestO j),
      fun j hj => (List.mem_cons.mp hj).elim (· ▸ ⟨fun e' he' => sanPureOk_mono (.refl _) (hextA.trans hextB) (hlo e' he'), fun e' he' => sanPureOk_mono hextM hextB (hhi e' he')⟩) (sanBoxOk_mono hext1 (.refl _) hrestP j)⟩
private theorem sanitizeBox_getElem?_inv {locals : List Var} :
    ∀ {sA sB : Sanitizer} {xs ys : BoxExpr}, sA.WellFormed → BoxVarsLt sA.initVarId xs → sanitizeBox sA locals xs = .ok (ys, sB) →
      ∀ (d : Nat) (a b : IntervalExpr), ys[d]? = some a → xs[d]? = some b →
        ∃ s₁ s₂, s₁.WellFormed ∧ sA.Extends s₁ ∧ s₂.Extends sB ∧ sanitizeInterval s₁ locals b = .ok (a, s₂) ∧
          (∀ e, b.min = some e → ∀ v, exprMentionsVar v e = true → v.id < s₁.initVarId) ∧ (∀ e, b.max = some e → ∀ v, exprMentionsVar v e = true → v.id < s₁.initVarId)
  | _, _, [], _, _, _, _, _, _, _, _, hb => by simp at hb
  | sA, _, x :: rest, _, hwf, hxV, h0, d, a, b, hga, hgb => by
    simp only [sanitizeBox] at h0; peel_monad at h0; rcases h0 with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
    obtain ⟨hxMin, hxMax⟩ := hxV x List.mem_cons_self; obtain ⟨hwfM, hextM, _, _⟩ := sanitizeInterval_props hwf hxMin hxMax h1
    have hRestV : BoxVarsLt _ rest := fun j hj => ⟨fun e he v hv => hextM.init_eq ▸ (hxV j (.tail _ hj)).1 e he v hv, fun e he v hv => hextM.init_eq ▸ (hxV j (.tail _ hj)).2 e he v hv⟩
    obtain ⟨_, hextE, _, _⟩ := sanitizeBox_props hwfM hRestV h2
    cases d with
    | zero => simp at hga hgb; subst hga; subst hgb; exact ⟨sA, _, hwf, .refl _, hextE, h1, hxMin, hxMax⟩
    | succ d' => obtain ⟨s₁, s₂, hwf₁, he₁, he₂, hiv, hmn, hmx⟩ := sanitizeBox_getElem?_inv hwfM hRestV h2 d' a b hga hgb; exact ⟨s₁, s₂, hwf₁, hextM.trans he₁, he₂, hiv, hmn, hmx⟩
private theorem sanitizeInterval_evalIntervalBounds_eq {fnEnv : PureExprEnv} {sA sB sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env} {dimBounds : Var → Option Interval}
    (hwf : sA.WellFormed) (hExt : sB.Extends sanFull) (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
    (hDim : ∀ v, (dimBounds v).isSome = true → v ∈ locals ∧ v.id < sA.initVarId ∧ v ∉ sA.externalSyms) {x x' : IntervalExpr}
    (hMin : ∀ e, x.min = some e → ∀ v, exprMentionsVar v e = true → v.id < sA.initVarId)
    (hMax : ∀ e, x.max = some e → ∀ v, exprMentionsVar v e = true → v.id < sA.initVarId) (h : sanitizeInterval sA locals x = .ok (x', sB)) :
    evalIntervalBounds fnEnv curEnv dimBounds x' = evalIntervalBounds fnEnv rootEnv dimBounds x := by
  simp only [sanitizeInterval] at h; peel_monad at h; rcases h with ⟨⟨_, sm⟩, hm, ⟨_, _⟩, hM, rfl, rfl⟩; dsimp only at *
  obtain ⟨hwfm, hextm, _⟩ := sanitizeOptExpr_props hwf hMin hm; obtain ⟨_, hextM, _⟩ := sanitizeOptExpr_props hwfm (fun e he v hv => hextm.init_eq ▸ hMax e he v hv) hM
  have hDimM : ∀ v, (dimBounds v).isSome = true → v ∈ locals ∧ v.id < sm.initVarId ∧ v ∉ sm.externalSyms := fun v hv => by rw [hextm.init_eq, hextm.ext_eq]; exact hDim v hv
  rcases x with ⟨_ | e₁, _ | e₂⟩ <;> simp only [sanitizeOptExpr] at hm hM <;> peel_monad at hm hM
  · rcases hm with ⟨rfl, rfl⟩; rcases hM with ⟨rfl, rfl⟩; rfl
  · rcases hm with ⟨rfl, rfl⟩; rcases hM with ⟨⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *; simp only [evalIntervalBounds, sanitizeExpr_evalExprBounds_eq hwfm hExt hs hDimM e₂ (fun v hv => hextm.init_eq ▸ hMax e₂ rfl v hv) h2]
  · rcases hm with ⟨⟨_, _⟩, h1, rfl, rfl⟩; rcases hM with ⟨rfl, rfl⟩; dsimp only at *; simp only [evalIntervalBounds, sanitizeExpr_evalExprBounds_eq hwf (hextM.trans hExt) hs hDim e₁ (hMin e₁ rfl) h1]
  · rcases hm with ⟨⟨_, _⟩, h1, rfl, rfl⟩; rcases hM with ⟨⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
    simp only [evalIntervalBounds, sanitizeExpr_evalExprBounds_eq hwf (hextM.trans hExt) hs hDim e₁ (hMin e₁ rfl) h1, sanitizeExpr_evalExprBounds_eq hwfm hExt hs hDimM e₂ (fun v hv => hextm.init_eq ▸ hMax e₂ rfl v hv) h2]
private theorem sanitizeOptExprList_shape {locals : List Var} :
    ∀ {sA sB : Sanitizer} {xs ys : List (Option Expr)}, sanitizeOptExprList sA locals xs = .ok (ys, sB) →
      ys.length = xs.length ∧ ∀ (d : Nat), (ys[d]?.bind id).isSome = (xs[d]?.bind id).isSome
  | _, _, [], _, h => by simp only [sanitizeOptExprList] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, fun _ => rfl⟩
  | _, _, none :: _, _, h => by simp only [sanitizeOptExprList] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, hr, rfl, rfl⟩; obtain ⟨hl, hs⟩ := sanitizeOptExprList_shape hr; exact ⟨by simp [hl], fun d => by cases d <;> [rfl; simpa using hs _]⟩
  | _, _, some _ :: _, _, h => by simp only [sanitizeOptExprList] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, _, ⟨_, _⟩, hr, rfl, rfl⟩; obtain ⟨hl, hs⟩ := sanitizeOptExprList_shape hr; exact ⟨by simp [hl], fun d => by cases d <;> [rfl; simpa using hs _]⟩
private theorem sanitizeExprList_len_eval {locals : List Var} :
    ∀ {sA sB : Sanitizer} {xs ys : List Expr}, sA.WellFormed →
      (∀ v, exprMentionsVarList v xs = true → v.id < sA.initVarId) → sanitizeExprList sA locals xs = .ok (ys, sB) →
      ys.length = xs.length ∧ ∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
        sB.Extends sanFull → sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv → ys.mapM (evalPureInt fnEnv curEnv) = xs.mapM (evalPureInt fnEnv rootEnv)
  | _, _, [], _, _, _, h => by simp only [sanitizeExprList] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, fun _ _ => rfl⟩
  | _, _, x :: rest, _, hwf, hxV, h => by
    simp only [sanitizeExprList] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, hx, ⟨_, _⟩, hr, rfl, rfl⟩; dsimp only at *
    have hxv : ∀ v, exprMentionsVar v x = true → v.id < _ := fun v hv => hxV v (by simp [exprMentionsVarList, hv])
    obtain ⟨hwfM, hextM, _, _, _⟩ := sanitizeExpr_props x hwf hxv hx
    have hrv : ∀ v, exprMentionsVarList v rest = true → v.id < _ := fun v hv => hextM.init_eq ▸ hxV v (by simp [exprMentionsVarList, hv])
    obtain ⟨_, hextE, _, _, _⟩ := sanitizeExprList_props rest hwfM hrv hr; obtain ⟨hlR, hEvR⟩ := sanitizeExprList_len_eval hwfM hrv hr
    exact ⟨by simp [hlR], fun hE hS => by simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure, sanitizeExpr_evalPureInt_eq hwf (hextE.trans hE) hS hxv hx, hEvR hE hS]⟩
private theorem addRepl_props (s : Sanitizer) (rhs : Expr) :
    s.Extends (s.addReplacement rhs).2 ∧ ((s.addReplacement rhs).1, rhs) ∈ (s.addReplacement rhs).2.replacements :=
  ⟨Sanitizer.addReplacement_extends s rhs, by simp [Sanitizer.addReplacement]⟩
private theorem sanitizeBox_extBuf_extra {v : Var} :
    ∀ {sA sB : Sanitizer} {ds : List Nat} {sb : BoxExpr}, v ∈ sA.externalSyms →
      sanitizeBox sA [] (ds.map fun d => IntervalExpr.bounds (.bufMin v d) (.bufMax v d)) = .ok (sb, sB) →
      sA.Extends sB ∧ isBoundedBox sb = true ∧ ∀ iv ∈ sb,
        (∀ e, iv.min = some e → exprHasNoBufField e = true ∧ ∀ w, exprMentionsVar w e = true → ∃ rhs, (w, rhs) ∈ sB.replacements) ∧
        (∀ e, iv.max = some e → exprHasNoBufField e = true ∧ ∀ w, exprMentionsVar w e = true → ∃ rhs, (w, rhs) ∈ sB.replacements)
  | _, _, [], _, _, h => by simp only [List.map_nil, sanitizeBox] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨.refl _, rfl, by simp⟩
  | sA, _, d :: restD, _, hvExt, h => by
    simp only [List.map_cons, sanitizeBox, sanitizeInterval, sanitizeOptExpr, IntervalExpr.bounds, Expr.bufMin, Expr.bufMax] at h; peel_monad at h
    rcases h with ⟨⟨_, _⟩, ⟨⟨_, _⟩, ⟨⟨_, _⟩, h1, rfl, rfl⟩, ⟨_, _⟩, ⟨⟨_, _⟩, h2, rfl, rfl⟩, rfl, rfl⟩, ⟨_, _⟩, hRest, rfl, rfl⟩; dsimp only at *
    simp only [sanitizeExpr, hvExt, ↓reduceIte] at h1; peel_monad at h1; rcases h1 with ⟨rfl, rfl⟩
    have ⟨hExtLo, hMemLo⟩ := addRepl_props sA (.bufField v (.min d)); have hvExtLo : v ∈ (sA.addReplacement (.bufField v (.min d))).2.externalSyms := hExtLo.ext_eq.symm ▸ hvExt
    simp only [sanitizeExpr, hvExtLo, ↓reduceIte] at h2; peel_monad at h2; rcases h2 with ⟨rfl, rfl⟩
    have ⟨hExtHi, hMemHi⟩ := addRepl_props (sA.addReplacement (.bufField v (.min d))).2 (.bufField v (.max d))
    obtain ⟨hExtEnd, hBndR, hExtraR⟩ := sanitizeBox_extBuf_extra (hExtHi.ext_eq.symm ▸ hvExtLo) hRest
    refine ⟨(hExtLo.trans hExtHi).trans hExtEnd, by simp only [isBoundedBox, List.all_cons, isBoundedInterval]; exact hBndR,
      fun iv hiv => (List.mem_cons.mp hiv).elim (· ▸ ⟨
        fun _ he => by cases he; exact ⟨rfl, fun w hw => by simp [exprMentionsVar] at hw; subst hw; exact ⟨_, hExtEnd.repl_sub _ (hExtHi.repl_sub _ hMemLo)⟩⟩,
        fun _ he => by cases he; exact ⟨rfl, fun w hw => by simp [exprMentionsVar] at hw; subst hw; exact ⟨_, hExtEnd.repl_sub _ hMemHi⟩⟩⟩) (hExtraR iv)⟩

/-! ### Stage 2 Correctness Theorems -/

/-- Unconditional totality of `evalLetExprBindings` on total sanitizer replacements:
    whenever every `v ∈ extSyms` is bound to `.buf _`, evaluating `san.replacements`
    always returns `.ok (sanEnv, st)` without failing! -/
theorem evalSanitizerReplacements_total {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {san : Sanitizer} (hwf : san.WellFormed)
    (hTotal : ∀ p ∈ san.replacements, isTotalSanReplacement san.externalSyms p.2 = true)
    {rootEnv : Env} (hExtBuf : ∀ v ∈ san.externalSyms, ∃ b, rootEnv.lookupBuf v = some b)
    (st : RuntimeState) :
    ∃ sanEnv, evalLetExprBindings fnEnv td rootEnv st san.replacements = .ok (sanEnv, st) := by
  suffices ∀ (ls : List (Var × Expr)) (env : Env),
      (∀ p ∈ ls, san.initVarId ≤ p.1.id ∧ isTotalSanReplacement san.externalSyms p.2 = true) →
      (∀ v ∈ san.externalSyms, ∃ b, env.lookupBuf v = some b) →
      ∃ env', evalLetExprBindings fnEnv td env st ls = .ok (env', st) from
    this san.replacements rootEnv (fun p hp => ⟨(hwf.repl_bounds p hp).1, hTotal p hp⟩) hExtBuf
  intro ls; induction ls with
  | nil => exact fun env _ _ => ⟨env, by simp [evalLetExprBindings]⟩
  | cons p rest ih =>
    intro env hls hbuf; rcases p with ⟨pv, pe⟩
    obtain ⟨hpGe, hpTot⟩ := hls (pv, pe) List.mem_cons_self; dsimp only at hpGe hpTot
    have ⟨val, hval⟩ : ∃ val, evalExpr fnEnv td env st pe = .ok (val, st) := by
      unfold isTotalSanReplacement at hpTot; split at hpTot <;> simp at hpTot
      all_goals (obtain ⟨b, hb⟩ := hbuf _ hpTot; exact ⟨_, by simp [evalExpr, hb]; rfl⟩)
    obtain ⟨env', henv'⟩ := ih (env.set pv val) (fun q hq => hls q (.tail _ hq)) fun v hv =>
      let ⟨b, hb⟩ := hbuf v hv; have := hwf.ext_lt v hv; ⟨b, by rw [env_lookupBuf_set_ne _ _ (by var_omega)]; exact hb⟩
    exact ⟨env', by simp only [evalLetExprBindings, bind, Except.bind, hval, henv']⟩

/-- Per-element shape and evaluation equivalence for `sanitizeBox`. -/
theorem sanitizeBox_getElem?_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env} :
    ∀ {xs ys : BoxExpr},
      san.WellFormed → san'.Extends sanFull →
      sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv →
      (∀ iv ∈ xs,
        (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId) ∧
        (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)) →
      sanitizeBox san locals xs = .ok (ys, san') →
      ∀ (d : Nat) (a b : IntervalExpr),
        ys[d]? = some a → xs[d]? = some b →
        a.min.isSome = b.min.isSome ∧ a.max.isSome = b.max.isSome ∧
        evalPureInterval fnEnv curEnv a = evalPureInterval fnEnv rootEnv b := by
  intro xs ys hwf hExtFull hSound hxV h0 d a b hga hgb
  obtain ⟨s₁, s₂, hwf₁, _, hExt₂, hiv, hmn, hmx⟩ := sanitizeBox_getElem?_inv hwf hxV h0 d a b hga hgb
  have hEv := sanitizeInterval_evalPureInterval_eq hwf₁ (hExt₂.trans hExtFull) hSound hmn hmx hiv
  simp only [sanitizeInterval] at hiv; peel_monad at hiv; rcases hiv with ⟨⟨_, _⟩, hm, ⟨_, _⟩, hM, rfl, rfl⟩
  exact ⟨sanitizeOptExpr_isSome hm, sanitizeOptExpr_isSome hM, hEv⟩

/-- Helper: `sanitizeFuncInput` preserves `WellFormed`, extends `san`, produces `BoxSafe`
    fields, and matches the original `FuncInput` under any `EnvSoundAt`. -/
theorem sanitizeFuncInput_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {san san' : Sanitizer} (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId)
    {f : Func} (hf : f ∈ spec.funcs) {inp : FuncInput} (hinp : inp ∈ f.inputs)
    {outDims : List Var} {sinp : SanitizedFuncInput}
    (h : sanitizeFuncInput san outDims inp = .ok (sinp, san')) :
    san'.WellFormed ∧ san.Extends san' ∧
    sinp.orig = inp ∧
    sinp.bounds.length = inp.bounds.length ∧
    sinp.inputCrop.length = inp.inputCrop.length ∧
    sinp.outputCrop.length = inp.outputCrop.length ∧
    sinp.outputSlice.length = inp.outputSlice.length ∧
    (∀ iv ∈ sinp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
    (∀ iv ∈ sinp.inputCrop,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
    (∀ iv ∈ sinp.outputCrop,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
    (isPureExprOptList sinp.outputSlice = true ∧ exprHasNoBufFieldOptList sinp.outputSlice = true ∧
      ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
    -- `outputSlice` preserves `isSome` positions (so `unslicedDim` and `dropSlicedCoords` are IDENTICAL!).
    (∀ (d : Nat), (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome) ∧
    -- Equivalence under any `sanFull` extending `san'`.
    (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
      san'.Extends sanFull →
      sanFull.EnvSoundAt fnEnv outDims rootEnv sanEnv curEnv →
      evalPureBox fnEnv curEnv sinp.bounds = evalPureBox fnEnv rootEnv inp.bounds) ∧
    (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
      san'.Extends sanFull →
      sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
      evalPureBox fnEnv curEnv sinp.inputCrop = evalPureBox fnEnv rootEnv inp.inputCrop ∧
      evalPureBox fnEnv curEnv sinp.outputCrop = evalPureBox fnEnv rootEnv inp.outputCrop ∧
      evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice =
        evalOptIntExprList fnEnv (fun _ => false) rootEnv {} inp.outputSlice ∧
      (∀ (d : Nat) (icS icO : IntervalExpr),
        sinp.inputCrop[d]? = some icS → inp.inputCrop[d]? = some icO →
        icS.min.isSome = icO.min.isSome ∧ icS.max.isSome = icO.max.isSome ∧
        evalPureInterval fnEnv curEnv icS = evalPureInterval fnEnv rootEnv icO) ∧
      isPureExprOptList inp.outputSlice = true ∧
      ∀ iv ∈ inp.outputCrop,
        (∀ e, iv.min = some e → isPureExpr e = true) ∧
        (∀ e, iv.max = some e → isPureExpr e = true)) ∧
    -- Bounds-evaluation equivalence against `Correctness.evalFuncInputBounds`!
    (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env}
        {dimBounds : Var → Option Interval},
      san'.Extends sanFull →
      sanFull.EnvSoundAt fnEnv outDims rootEnv sanEnv curEnv →
      (∀ v, (dimBounds v).isSome = true → v ∈ outDims ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) →
      ∀ (d : Nat) (ivS ivO : IntervalExpr),
        sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
        evalIntervalBounds fnEnv curEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO) := by
  have hBL := base_le_init hv hInit; simp only [sanitizeFuncInput] at h; peel_monad at h
  rcases h with ⟨⟨_, _⟩, hB, ⟨_, _⟩, hIC, ⟨_, _⟩, hOC, ⟨_, _⟩, hOS, rfl, rfl⟩; dsimp only at *
  have hBV := boxVarsLt_of_le hv hf (fun _ => funcInput_bounds_mentions_le hinp)
  have hICV := boxVarsLt_of_le hv hf (fun _ => funcInput_inputCrop_mentions_le hinp)
  have hOCV := boxVarsLt_of_le hv hf (fun _ => funcInput_outputCrop_mentions_le hinp)
  have hOSBase : ∀ v, exprMentionsVarOptList v inp.outputSlice = true → v.id < sched.baseVarId := fun v hv' => by
    have := Nat.le_trans (funcInput_outputSlice_mentions_le hinp hv') (mem_funcs_le_specMaxVarId hf); rw [hv.baseVarId_eq]; omega
  obtain ⟨hwf₁, hext₁, hlenB, _, hBProps⟩ := sanitizeBox_extra hwf hBL hBV hB
  obtain ⟨hwf₂, hext₂, hlenIC, _, hICProps⟩ := sanitizeBox_extra hwf₁ (hext₁.init_eq.symm ▸ hBL) hICV hIC
  obtain ⟨hwf₃, hext₃, hlenOC, hOCOrig, hOCProps⟩ := sanitizeBox_extra hwf₂ ((hext₁.trans hext₂).init_eq.symm ▸ hBL) hOCV hOC
  have hExt03 := hext₁.trans (hext₂.trans hext₃)
  have hOSV : ∀ v, exprMentionsVarOptList v inp.outputSlice = true → v.id < _ := fun v hv' => Nat.lt_of_lt_of_le (hOSBase v hv') (hExt03.init_eq.symm ▸ hBL)
  obtain ⟨hwf₄, hext₄, hpOSOrig, hpOS', hvOS'⟩ := sanitizeOptExprList_props inp.outputSlice hwf₃ hOSV hOS
  obtain ⟨hlenOS, hShapeOS⟩ := sanitizeOptExprList_shape hOS; have hExt14 := hext₂.trans (hext₃.trans hext₄); have hExt24 := hext₃.trans hext₄
  refine ⟨hwf₄, hext₁.trans hExt14, rfl, hlenB, hlenIC, hlenOC, hlenOS, sanBoxOk_mono (.refl _) hExt14 hBProps,
    sanBoxOk_mono hext₁ hExt24 hICProps, sanBoxOk_mono (hext₁.trans hext₂) hext₄ hOCProps,
    sanPureOk_mono hExt03 (.refl _) (sanPureOk_of_step hpOS' (sanitizeOptExprList_noBufField _ hOS) hOSBase hvOS'), hShapeOS,
    fun hEF hS => sanitizeBox_evalPureBox_eq hwf (hExt14.trans hEF) hS (boxVarsLt_mono hBL hBV) hB,
    fun hEF hS => ⟨sanitizeBox_evalPureBox_eq hwf₁ (hExt24.trans hEF) hS (boxVarsLt_mono (hext₁.init_eq.symm ▸ hBL) hICV) hIC,
      sanitizeBox_evalPureBox_eq hwf₂ (hext₄.trans hEF) hS (boxVarsLt_mono ((hext₁.trans hext₂).init_eq.symm ▸ hBL) hOCV) hOC,
      sanitizeOptExprList_eval_eq hwf₃ hEF hS inp.outputSlice hOSV hOS,
      sanitizeBox_getElem?_eval_eq hwf₁ (hExt24.trans hEF) hS (boxVarsLt_mono (hext₁.init_eq.symm ▸ hBL) hICV) hIC, hpOSOrig, hOCOrig⟩,
    fun hEF hS hDim d ivS ivO hgetS hgetO => ?_⟩
  obtain ⟨s₁, s₂, hwfS, hE1, hE2, hiv, hmn, hmx⟩ := sanitizeBox_getElem?_inv hwf (boxVarsLt_mono hBL hBV) hB d ivS ivO hgetS hgetO
  exact sanitizeInterval_evalIntervalBounds_eq hwfS (hE2.trans (hExt14.trans hEF)) hS (fun v hv' => by rw [hE1.init_eq, hE1.ext_eq]; exact hDim v hv') hmn hmx hiv

/-! ### Section 1: Sanitization & Hoisting Stage Lemmas -/

theorem mem_buffers_sym_lt_nextVarId {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    b.sym.id < sched.baseVarId ∧ b.sym.id < sched.nextVarId := by
  have h1 := mem_buffers_le_specMaxVarId hb; unfold bufferExprMaxVarId at h1
  have := Nat.le_trans (Nat.le_max_left _ _) h1; rw [hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega

theorem repl_var_not_bufSym {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed) (hInit : san.initVarId = sched.nextVarId)
    {v : Var} {rhs : Expr} (hmem : (v, rhs) ∈ san.replacements) :
    v ∉ spec.buffers.map (·.sym) := by
  intro hbuf; obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp hbuf
  have := (mem_buffers_sym_lt_nextVarId hv hbMem).2; have hge := (hwf.repl_bounds (v, rhs) hmem).1
  dsimp only at hge; rw [hInit] at hge; rw [hbSym] at *; omega

theorem sanitizeExtOutputBoxes_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) :
    ∀ {outs : List Var} {san san' : Sanitizer} {boxes : List (Var × BoxExpr)},
      san.WellFormed → san.initVarId = sched.nextVarId →
      san.externalSyms = spec.inputs ++ spec.outputs →
      (∀ v ∈ outs, v ∈ spec.outputs) →
      outs.Nodup →
      sanitizeExtOutputBoxes spec san outs = .ok (boxes, san') →
      san'.WellFormed ∧ san.Extends san' ∧
      boxes.map Prod.fst = outs ∧
      ∀ v box, (v, box) ∈ boxes →
        ∃ b, spec.findBuffer? v = some b ∧
          box.length = b.dims.length ∧
          isBoundedBox box = true ∧
          (∀ sanFull, san'.Extends sanFull → sanFull.WellFormed →
            BoxSafe (OkVarAtScope spec sched sanFull 0) box) ∧
          (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env} {ob : BufferVal},
            san'.Extends sanFull →
            sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
            rootEnv.lookupBuf v = some ob →
            evalPureBox fnEnv curEnv box =
              .ok ((List.range b.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max)))
  | [], _, _, _, hwf, _, _, _, _, h => by simp only [sanitizeExtOutputBoxes] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, by simp⟩
  | v :: rest, san, _, _, hwf, hInit, hExt, hOuts, hNd, h => by
    have hvOut : v ∈ spec.outputs := hOuts v List.mem_cons_self; simp only [sanitizeExtOutputBoxes] at h
    cases hfb : spec.findBuffer? v with | none => simp [hfb, bind, Except.bind] at h | some bExpr =>
    simp only [hfb] at h; peel_monad at h; rcases h with ⟨_, rfl, ⟨sanBox, san₁⟩, hSB, ⟨restBoxes, san₂⟩, hRec, rfl, rfl⟩; dsimp only at *
    have hvLt : v.id < san.initVarId := by have := mem_outputs_le_specMaxVarId hvOut; rw [hInit, hv.nextVarId_eq]; unfold LoopNest.size; omega
    have hRawVars : BoxVarsLt san.initVarId ((List.range bExpr.dims.length).map fun d => IntervalExpr.bounds (.bufMin v d) (.bufMax v d)) := by
      intro iv hiv; simp only [List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨d, _, rfl⟩
      exact ⟨fun _ he _ hw => by cases he; simp [Expr.bufMin, exprMentionsVar] at hw; subst hw; exact hvLt,
             fun _ he _ hw => by cases he; simp [Expr.bufMax, exprMentionsVar] at hw; subst hw; exact hvLt⟩
    obtain ⟨hwf₁, hext₁, hlenSB, hSBProps⟩ := sanitizeBox_props hwf hRawVars hSB
    obtain ⟨_, hBndSB, hReplSB⟩ := sanitizeBox_extBuf_extra (by rw [hExt]; exact List.mem_append_right _ hvOut) hSB
    obtain ⟨hwf₂, hext₂, hMapEq, hRestProps⟩ :=
      sanitizeExtOutputBoxes_props hv hwf₁ (hext₁.init_eq.trans hInit) (hext₁.ext_eq.trans hExt) (fun w hw => hOuts w (.tail _ hw)) (List.nodup_cons.mp hNd).2 hRec
    refine ⟨hwf₂, hext₁.trans hext₂, by simp [hMapEq], fun w box hmem => (List.mem_cons.mp hmem).elim (fun heq => ?_) (hRestProps w box)⟩
    rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
    refine ⟨bExpr, hfb, by simpa using hlenSB, hBndSB, fun sanFull hEF hwfF iv hiv => ?_, ?_⟩
    · have hE1F := hext₂.trans hEF; have hIF := hE1F.init_eq.trans (hext₁.init_eq.trans hInit)
      have mkS {e : Expr} (h1 : isPureExpr e = true ∧ ∀ u, exprMentionsVar u e = true → u.id < san₁.nextVarId ∧ u ∉ san.externalSyms)
          (h2 : exprHasNoBufField e = true ∧ ∀ u, exprMentionsVar u e = true → ∃ rhs, (u, rhs) ∈ san₁.replacements) : ExprSafe (OkVarAtScope spec sched sanFull 0) e :=
        ⟨h1.1, h2.1, fun u hu => let ⟨rhs, hr⟩ := h2.2 u hu; let hrF := hE1F.repl_sub _ hr
          okVarAtScope_of_sanitized hwfF hIF (Nat.lt_of_lt_of_le (h1.2 u hu).1 hE1F.next_le) (repl_var_not_bufSym hv hwfF hIF hrF) (Or.inr ⟨rhs, hrF⟩)⟩
      exact ⟨fun e he => mkS ((hSBProps iv hiv).1 e he) ((hReplSB iv hiv).1 e he), fun e he => mkS ((hSBProps iv hiv).2 e he) ((hReplSB iv hiv).2 e he)⟩
    · intro fnEnv sanFull rootEnv sanEnv curEnv ob hEF hS hLk
      rw [sanitizeBox_evalPureBox_eq hwf (hext₂.trans hEF) hS hRawVars hSB]
      suffices ∀ ds : List Nat, evalPureBox fnEnv rootEnv (ds.map fun d => IntervalExpr.bounds (.bufMin w d) (.bufMax w d)) =
          .ok (ds.map fun d => (some (ob.dim d).min, some (ob.dim d).max)) from this _
      intro ds; induction ds with
      | nil => rfl
      | cons d _ ihD =>
        have hEvIv : evalPureInterval fnEnv rootEnv (IntervalExpr.bounds (.bufMin w d) (.bufMax w d)) = .ok (some (ob.dim d).min, some (ob.dim d).max) :=
          (evalPureInterval_iff ..).mpr ⟨by simp [OptEndpointEval, evalPureInt, evalPureExpr, IntervalExpr.bounds, Expr.bufMin, evalExpr, hLk, evalBufField, Except.map, bind, Except.bind],
            by simp [OptEndpointEval, evalPureInt, evalPureExpr, IntervalExpr.bounds, Expr.bufMax, evalExpr, hLk, evalBufField, Except.map, bind, Except.bind]⟩
        simp only [List.map_cons, evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure, hEvIv] at ihD ⊢; rw [ihD]

theorem sanitizeFuncInputs_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {f : Func} (hf : f ∈ spec.funcs) {outDims : List Var} :
    ∀ {inps : List FuncInput} {san san' : Sanitizer} {sInps : List SanitizedFuncInput},
      san.WellFormed → san.initVarId = sched.nextVarId →
      (∀ inp ∈ inps, inp ∈ f.inputs) →
      sanitizeFuncInputs san outDims inps = .ok (sInps, san') →
      san'.WellFormed ∧ san.Extends san' ∧
      sInps.length = inps.length ∧
      ∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
        sInps[i]? = some sinp → inps[i]? = some inp →
        sinp.orig = inp ∧
        sinp.bounds.length = inp.bounds.length ∧
        sinp.inputCrop.length = inp.inputCrop.length ∧
        sinp.outputCrop.length = inp.outputCrop.length ∧
        sinp.outputSlice.length = inp.outputSlice.length ∧
        (∀ (d : Nat), (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome) ∧
        (∀ iv ∈ sinp.bounds,
          (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
            ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
          (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
            ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
        (∀ iv ∈ sinp.inputCrop,
          (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
            ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
          (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
            ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
        (∀ iv ∈ sinp.outputCrop,
          (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
            ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
          (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
            ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
        (isPureExprOptList sinp.outputSlice = true ∧ exprHasNoBufFieldOptList sinp.outputSlice = true ∧
          ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
        (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
          san'.Extends sanFull →
          sanFull.EnvSoundAt fnEnv outDims rootEnv sanEnv curEnv →
          evalPureBox fnEnv curEnv sinp.bounds = evalPureBox fnEnv rootEnv inp.bounds) ∧
        (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
          san'.Extends sanFull →
          sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
          evalPureBox fnEnv curEnv sinp.inputCrop = evalPureBox fnEnv rootEnv inp.inputCrop ∧
          evalPureBox fnEnv curEnv sinp.outputCrop = evalPureBox fnEnv rootEnv inp.outputCrop ∧
          evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice =
            evalOptIntExprList fnEnv (fun _ => false) rootEnv {} inp.outputSlice ∧
          (∀ (d : Nat) (icS icO : IntervalExpr),
            sinp.inputCrop[d]? = some icS → inp.inputCrop[d]? = some icO →
            icS.min.isSome = icO.min.isSome ∧ icS.max.isSome = icO.max.isSome ∧
            evalPureInterval fnEnv curEnv icS = evalPureInterval fnEnv rootEnv icO) ∧
          isPureExprOptList inp.outputSlice = true ∧
      ∀ iv ∈ inp.outputCrop,
        (∀ e, iv.min = some e → isPureExpr e = true) ∧
        (∀ e, iv.max = some e → isPureExpr e = true)) ∧
        (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env}
            {dimBounds : Var → Option Interval},
          san'.Extends sanFull →
          sanFull.EnvSoundAt fnEnv outDims rootEnv sanEnv curEnv →
          (∀ v, (dimBounds v).isSome = true → v ∈ outDims ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) →
          ∀ (d : Nat) (ivS ivO : IntervalExpr),
            sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
            evalIntervalBounds fnEnv curEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO)
  | [], _, _, _, hwf, _, _, h => by simp only [sanitizeFuncInputs] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, fun _ _ _ h1 => by simp at h1⟩
  | inp :: rest, _, _, _, hwf, hInit, hInps, h => by
    simp only [sanitizeFuncInputs] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
    obtain ⟨hwf₁, hext₁, hOrig, hLB, hLIC, hLOC, hLOS, hB, hIC, hOC, hOS, hSh, hEvB, hEvC, hEvIB⟩ := sanitizeFuncInput_props hv hwf hInit hf (hInps inp List.mem_cons_self) h1
    obtain ⟨hwf₂, hext₂, hLenR, hRest⟩ := sanitizeFuncInputs_props hv hf hwf₁ (hext₁.init_eq.trans hInit) (fun x hx => hInps x (.tail _ hx)) h2
    refine ⟨hwf₂, hext₁.trans hext₂, by simp [hLenR], fun i sinp origInp hgi hgo => ?_⟩
    cases i with
    | zero => simp at hgi hgo; subst hgi; subst hgo; exact sanInp_mono (.refl _) hext₂ ⟨hOrig, hLB, hLIC, hLOC, hLOS, hSh, hB, hIC, hOC, hOS, hEvB, hEvC, hEvIB⟩
    | succ i' => exact sanInp_mono hext₁ (.refl _) (hRest i' sinp origInp hgi hgo)

theorem sanitizeLoopNodes_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) :
    ∀ {nodes : List LoopNode} {san san' : Sanitizer} {res : List (Expr × Expr)},
      san.WellFormed → san.initVarId = sched.nextVarId →
      (∀ n ∈ nodes, n ∈ spec.loops.loops) →
      sanitizeLoopNodes san nodes = .ok (res, san') →
      san'.WellFormed ∧ san.Extends san' ∧
      res.length = nodes.length ∧
      ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode),
        res[i]? = some p → nodes[i]? = some node →
        (isPureExpr p.1 = true ∧ exprHasNoBufField p.1 = true ∧
          ∀ v, exprMentionsVar v p.1 = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
        (isPureExpr p.2 = true ∧ exprHasNoBufField p.2 = true ∧
          ∀ v, exprMentionsVar v p.2 = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
        (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
          san'.Extends sanFull →
          sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
          evalPureInt fnEnv curEnv p.1 = evalPureInt fnEnv rootEnv node.step ∧
          evalPureInt fnEnv curEnv p.2 = evalPureInt fnEnv rootEnv node.maxWorkers)
  | [], _, _, _, hwf, _, _, h => by simp only [sanitizeLoopNodes] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, fun _ _ _ h1 => by simp at h1⟩
  | node :: rest, _, _, _, hwf, hInit, hNodes, h => by
    simp only [sanitizeLoopNodes] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, ⟨_, _⟩, h3, rfl, rfl⟩; dsimp only at *
    have hnLe := mem_loops_le_specMaxVarId (hNodes node List.mem_cons_self); have hBL := base_le_init hv hInit
    have hStepV : ∀ v, exprMentionsVar v node.step = true → v.id < sched.baseVarId := fun v hv' => by have := Nat.le_trans (loopNode_step_mentions_le hv') hnLe; rw [hv.baseVarId_eq]; omega
    have hMwV : ∀ v, exprMentionsVar v node.maxWorkers = true → v.id < sched.baseVarId := fun v hv' => by have := Nat.le_trans (loopNode_maxWorkers_mentions_le hv') hnLe; rw [hv.baseVarId_eq]; omega
    obtain ⟨hwf₁, hext₁, _, hpS, hvsS⟩ := sanitizeExpr_props node.step hwf (fun v hv' => Nat.lt_of_lt_of_le (hStepV v hv') hBL) h1
    obtain ⟨hwf₂, hext₂, _, hpM, hvsM⟩ := sanitizeExpr_props node.maxWorkers hwf₁ (fun v hv' => hext₁.init_eq ▸ Nat.lt_of_lt_of_le (hMwV v hv') hBL) h2
    obtain ⟨hwf₃, hext₃, hLenR, hRest⟩ := sanitizeLoopNodes_props hv hwf₂ ((hext₁.trans hext₂).init_eq.trans hInit) (fun x hx => hNodes x (.tail _ hx)) h3
    refine ⟨hwf₃, hext₁.trans (hext₂.trans hext₃), by simp [hLenR], fun i p nd hgp hgn => ?_⟩
    cases i with
    | zero =>
      simp at hgp hgn; subst hgp; subst hgn
      exact ⟨sanPureOk_mono (.refl _) (hext₂.trans hext₃) (sanPureOk_of_step hpS (sanitizeExpr_noBufField _ h1) hStepV hvsS),
        sanPureOk_mono hext₁ hext₃ (sanPureOk_of_step hpM (sanitizeExpr_noBufField _ h2) hMwV hvsM),
        fun hEF hS => ⟨sanitizeExpr_evalPureInt_eq hwf ((hext₂.trans hext₃).trans hEF) hS (fun v hv' => Nat.lt_of_lt_of_le (hStepV v hv') hBL) h1,
          sanitizeExpr_evalPureInt_eq hwf₁ (hext₃.trans hEF) hS (fun v hv' => hext₁.init_eq ▸ Nat.lt_of_lt_of_le (hMwV v hv') hBL) h2⟩⟩
    | succ i' => let ⟨r1, r2, r3⟩ := hRest i' p nd hgp hgn; exact ⟨sanPureOk_mono (hext₁.trans hext₂) (.refl _) r1, sanPureOk_mono (hext₁.trans hext₂) (.refl _) r2, r3⟩

theorem sanitizeInternalElemSizes_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) :
    ∀ {bufs : List BufferExpr} {san san' : Sanitizer} {res : List (Var × Expr)},
      san.WellFormed → san.initVarId = sched.nextVarId →
      (∀ b ∈ bufs, b ∈ spec.buffers) →
      (bufs.map (·.sym)).Nodup →
      sanitizeInternalElemSizes spec san bufs = .ok (res, san') →
      san'.WellFormed ∧ san.Extends san' ∧
      (res.map Prod.fst).Nodup ∧
      (∀ p ∈ res, ∃ b ∈ bufs, b.sym = p.1 ∧ b.sym ∉ spec.inputs ∧ b.sym ∉ spec.outputs ∧ b.constant.isNone = true) ∧
      (∀ b ∈ bufs, b.sym ∉ spec.inputs → b.sym ∉ spec.outputs →
        (∀ cb, b.constant = some cb → b.dims.length = cb.dims.length) ∧
        (b.constant.isNone = true →
          ∃ sz, res.find? (fun p => p.1 == b.sym) = some (b.sym, sz) ∧
            isPureExpr sz = true ∧ exprHasNoBufField sz = true ∧
            (∀ v, exprMentionsVar v sz = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
            (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
              san'.Extends sanFull →
              sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
              evalPureInt fnEnv curEnv sz = evalPureInt fnEnv rootEnv b.elemSize)))
  | [], _, _, _, hwf, _, _, _, h => by simp only [sanitizeInternalElemSizes] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, List.nodup_nil, by simp, by simp⟩
  | b :: rest, san, _, _, hwf, hInit, hBufs, hNd, h => by
    simp only [List.map_cons, List.nodup_cons] at hNd; obtain ⟨hNotInRest, hNdRest⟩ := hNd; simp only [sanitizeInternalElemSizes] at h
    by_cases hExtB : (b.sym ∈ spec.inputs || b.sym ∈ spec.outputs) = true
    · simp only [hExtB, ↓reduceIte] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, hr, rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, hNdR, hMemR, hRestP⟩ := sanitizeInternalElemSizes_props hv hwf hInit (fun x hx => hBufs x (.tail _ hx)) hNdRest hr
      exact ⟨hwf₁, hext₁, hNdR, fun p hp => let ⟨x, hx, hxp⟩ := hMemR p hp; ⟨x, .tail _ hx, hxp⟩,
        fun x hx hni hno => (List.mem_cons.mp hx).elim (fun he => by subst he; simp [hni, hno] at hExtB) (fun hxr => hRestP x hxr hni hno)⟩
    · simp only [hExtB, Bool.false_eq_true, ↓reduceIte] at h
      have hniB : b.sym ∉ spec.inputs := fun hc => (by simp [hc] at hExtB); have hnoB : b.sym ∉ spec.outputs := fun hc => by simp [hc] at hExtB
      cases hcb : b.constant with
      | some cb =>
        simp only [hcb] at h; split at h; · simp at h
        rename_i hlen; simp_bool at hlen; peel_monad at h; rcases h with ⟨⟨_, _⟩, hr, rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hNdR, hMemR, hRestP⟩ := sanitizeInternalElemSizes_props hv hwf hInit (fun x hx => hBufs x (.tail _ hx)) hNdRest hr
        exact ⟨hwf₁, hext₁, hNdR, fun p hp => let ⟨x, hx, hxp⟩ := hMemR p hp; ⟨x, .tail _ hx, hxp⟩,
          fun x hx hni hno => (List.mem_cons.mp hx).elim (fun he => by subst he; exact ⟨fun _ h' => by rw [hcb] at h'; cases h'; omega, fun hn => by simp [hcb] at hn⟩) (fun hxr => hRestP x hxr hni hno)⟩
      | none =>
        simp only [hcb] at h; split at h; · simp at h
        peel_monad at h; rcases h with ⟨⟨sz', san₁⟩, hsz, ⟨rest', san₂⟩, hr, rfl, rfl⟩; dsimp only at *
        have hBL := base_le_init hv hInit
        have hSzV : ∀ v, exprMentionsVar v b.elemSize = true → v.id < sched.baseVarId := fun v hv' => by have := Nat.le_trans (bufferExpr_elemSize_mentions_le hv') (mem_buffers_le_specMaxVarId (hBufs b List.mem_cons_self)); rw [hv.baseVarId_eq]; omega
        obtain ⟨hwf₁, hext₁, _, hpSz, hvsSz⟩ := sanitizeExpr_props b.elemSize hwf (fun v hv' => Nat.lt_of_lt_of_le (hSzV v hv') hBL) hsz
        obtain ⟨hwf₂, hext₂, hNdR, hMemR, hRestP⟩ := sanitizeInternalElemSizes_props hv hwf₁ (hext₁.init_eq.trans hInit) (fun x hx => hBufs x (.tail _ hx)) hNdRest hr
        have hNotMemR : b.sym ∉ rest'.map Prod.fst := fun hm => by obtain ⟨p, hp, hpf⟩ := List.mem_map.mp hm; obtain ⟨x, hx, hxs, _⟩ := hMemR p hp; exact hNotInRest (List.mem_map.mpr ⟨x, hx, hxs.trans hpf⟩)
        refine ⟨hwf₂, hext₁.trans hext₂, List.nodup_cons.mpr ⟨hNotMemR, hNdR⟩,
          fun p hp => (List.mem_cons.mp hp).elim (· ▸ ⟨b, List.mem_cons_self, rfl, hniB, hnoB, by simp [hcb]⟩) (fun hpr => let ⟨x, hx, hxp⟩ := hMemR p hpr; ⟨x, .tail _ hx, hxp⟩), fun x hx hni hno => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hxr
        · obtain ⟨hp, hnb, hvs⟩ := sanPureOk_mono (.refl _) hext₂ (sanPureOk_of_step hpSz (sanitizeExpr_noBufField _ hsz) hSzV hvsSz)
          exact ⟨fun _ h' => by simp [hcb] at h', fun _ => ⟨sz', by simp, hp, hnb, hvs, fun hEF hS => sanitizeExpr_evalPureInt_eq hwf (hext₂.trans hEF) hS (fun v hv' => Nat.lt_of_lt_of_le (hSzV v hv') hBL) hsz⟩⟩
        · obtain ⟨hc1, hc2⟩ := hRestP x hxr hni hno
          exact ⟨hc1, fun hNone => let ⟨sz, hFind, hp, hnb, hvs, hEv⟩ := hc2 hNone; let ⟨hp', hnb', hvs'⟩ := sanPureOk_mono hext₁ (.refl _) ⟨hp, hnb, hvs⟩
            ⟨sz, by simp [beq_false_of_ne (fun heq => hNotInRest (List.mem_map.mpr ⟨x, hxr, heq.symm⟩)), hFind], hp', hnb', hvs', hEv⟩⟩

theorem allocateHoistedScalars_props :
    ∀ (nextId : Nat) (sfs : List SanitizedFunc),
      let (sfs', hoisted, finalId) := allocateHoistedScalars nextId sfs
      nextId ≤ finalId ∧
      sfs'.length = sfs.length ∧
      (hoisted.map Prod.fst).Nodup ∧
      (∀ p ∈ hoisted, nextId ≤ p.1.id ∧ p.1.id < finalId ∧
        ∃ sf ∈ sfs, (∃ opId origS attrs, sf.orig.kind = .call opId origS attrs) ∧ p.2 ∈ sf.scalars) ∧
      ∀ (i : Nat) (sf' sf : SanitizedFunc),
        sfs'[i]? = some sf' → sfs[i]? = some sf →
        sf'.orig = sf.orig ∧ sf'.inputs = sf.inputs ∧ sf'.scalars = sf.scalars ∧ sf'.extCover? = sf.extCover? ∧
        (∀ opId origScalars attrs, sf.orig.kind = .call opId origScalars attrs →
          sf'.scalarVars.length = sf.scalars.length ∧
          (∀ p ∈ sf'.scalarVars, p ∈ hoisted) ∧
          ∀ (k : Nat) (p : Var × Expr) (es : Expr),
            sf'.scalarVars[k]? = some p → sf'.scalars[k]? = some es → p.2 = es)
  | nextId, [] => by simp [allocateHoistedScalars]
  | nextId, sf :: rest => by
    unfold allocateHoistedScalars; cases hk : sf.orig.kind with
    | copy _ _ =>
      have ih := allocateHoistedScalars_props nextId rest; dsimp only at ih ⊢
      rcases hRec : allocateHoistedScalars nextId rest with ⟨rest', allRest, nextId₂⟩; rw [hRec] at ih
      obtain ⟨hLe, hLen, hNd, hRange, hGet⟩ := ih
      refine ⟨hLe, by simp [hLen], hNd, fun p hp => let ⟨h1, h2, sf0, hsf0, hck0, hsc⟩ := hRange p hp; ⟨h1, h2, sf0, .tail _ hsf0, hck0, hsc⟩, fun i sf' sf0 h1 h2 => ?_⟩
      cases i with | zero => simp at h1 h2; subst h1; subst h2; exact ⟨rfl, rfl, rfl, rfl, fun _ _ _ hc => by simp [hk] at hc⟩ | succ i' => exact hGet i' sf' sf0 h1 h2
    | call _ _ _ =>
      let svs : List (Var × Expr) := (sf.scalars.zipIdx).map fun (e, k) => (⟨nextId + k⟩, e)
      let nextId₁ := nextId + sf.scalars.length
      have ih := allocateHoistedScalars_props nextId₁ rest; dsimp only at ih ⊢
      rcases hRec : allocateHoistedScalars nextId₁ rest with ⟨rest', allRest, nextId₂⟩; rw [hRec] at ih
      obtain ⟨hLe, hLen, hNdR, hRangeR, hGetR⟩ := ih
      have hSvsNd : (svs.map Prod.fst).Nodup := by
        rw [List.nodup_iff_injective_getElem]; intro ⟨a, ha⟩ ⟨b, hb⟩ hab; simp [svs, var_eq_iff] at hab; exact Fin.ext (by omega)
      have hSvsRange : ∀ p ∈ svs, nextId ≤ p.1.id ∧ p.1.id < nextId₁ ∧ p.2 ∈ sf.scalars := by
        intro p hp; simp only [svs, List.mem_map] at hp; rcases hp with ⟨⟨e, k⟩, hmem, rfl⟩
        obtain ⟨j, hj, hget⟩ := List.getElem_of_mem hmem; have hj' : j < sf.scalars.length := by simpa using hj
        simp only [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hget; exact ⟨by dsimp; omega, by dsimp [nextId₁]; omega, hget.1 ▸ List.getElem_mem hj'⟩
      refine ⟨Nat.le_trans (Nat.le_add_right _ _) hLe, by simp [hLen],
        by rw [List.map_append]; exact List.nodup_append.mpr ⟨hSvsNd, hNdR, fun x hx y hy hxy => by
            obtain ⟨p1, hp1, rfl⟩ := List.mem_map.mp hx; obtain ⟨p2, hp2, hEq⟩ := List.mem_map.mp hy
            have h1 := (hSvsRange p1 hp1).2.1; have h2 := (hRangeR p2 hp2).1; dsimp [nextId₁] at h1 h2; subst hxy; rw [hEq] at h2; omega⟩,
        fun p hp => (List.mem_append.mp hp).elim
          (fun hp1 => let ⟨a, b, c⟩ := hSvsRange p hp1; ⟨a, Nat.lt_of_lt_of_le b hLe, sf, List.mem_cons_self, ⟨_, _, _, hk⟩, c⟩)
          (fun hp2 => let ⟨a, b, sf0, hsf0, hck0, c⟩ := hRangeR p hp2; ⟨Nat.le_trans (Nat.le_add_right _ _) a, b, sf0, .tail _ hsf0, hck0, c⟩), fun i sf' sf0 h1 h2 => ?_⟩
      cases i with
      | zero => simp at h1 h2; subst h1; subst h2; exact ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => ⟨by simp, fun p hp => List.mem_append_left _ hp, fun k p es hgp hge => by
          simp only [List.getElem?_map, List.getElem?_zipIdx, hge, Option.map_some, Option.some.injEq] at hgp; rw [← hgp]⟩⟩
      | succ i' => let ⟨c1, c2, c3, c4, c5⟩ := hGetR i' sf' sf0 h1 h2; exact ⟨c1, c2, c3, c4, fun op os at' hck => let ⟨l1, l2, l3⟩ := c5 op os at' hck; ⟨l1, fun p hp => List.mem_append_right _ (l2 p hp), l3⟩⟩

theorem sanitizeFuncRaw_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {san san' : Sanitizer} (hwf : san.WellFormed) (hInit : san.initVarId = sched.nextVarId)
    {f : Func} (hf : f ∈ spec.funcs) {sf : SanitizedFunc}
    (h : sanitizeFuncRaw spec san f = .ok (sf, san')) :
    san'.WellFormed ∧ san.Extends san' ∧
    sf.orig = f ∧
    sf.inputs.length = f.inputs.length ∧
    (∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
      sf.inputs[i]? = some sinp → f.inputs[i]? = some inp →
      sinp.orig = inp ∧
      sinp.bounds.length = inp.bounds.length ∧
      sinp.inputCrop.length = inp.inputCrop.length ∧
      sinp.outputCrop.length = inp.outputCrop.length ∧
      sinp.outputSlice.length = inp.outputSlice.length ∧
      (∀ (d : Nat), (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome) ∧
      (∀ iv ∈ sinp.bounds,
        (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
        (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
      (∀ iv ∈ sinp.inputCrop,
        (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
        (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
      (∀ iv ∈ sinp.outputCrop,
        (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
        (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
      (isPureExprOptList sinp.outputSlice = true ∧ exprHasNoBufFieldOptList sinp.outputSlice = true ∧
        ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
      (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
        san'.Extends sanFull →
        sanFull.EnvSoundAt fnEnv ((f.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
        evalPureBox fnEnv curEnv sinp.bounds = evalPureBox fnEnv rootEnv inp.bounds) ∧
      (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
        san'.Extends sanFull →
        sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
        evalPureBox fnEnv curEnv sinp.inputCrop = evalPureBox fnEnv rootEnv inp.inputCrop ∧
        evalPureBox fnEnv curEnv sinp.outputCrop = evalPureBox fnEnv rootEnv inp.outputCrop ∧
        evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice =
          evalOptIntExprList fnEnv (fun _ => false) rootEnv {} inp.outputSlice ∧
        (∀ (d : Nat) (icS icO : IntervalExpr),
          sinp.inputCrop[d]? = some icS → inp.inputCrop[d]? = some icO →
          icS.min.isSome = icO.min.isSome ∧ icS.max.isSome = icO.max.isSome ∧
          evalPureInterval fnEnv curEnv icS = evalPureInterval fnEnv rootEnv icO) ∧
        isPureExprOptList inp.outputSlice = true ∧
      ∀ iv ∈ inp.outputCrop,
        (∀ e, iv.min = some e → isPureExpr e = true) ∧
        (∀ e, iv.max = some e → isPureExpr e = true)) ∧
      (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env}
          {dimBounds : Var → Option Interval},
        san'.Extends sanFull →
        sanFull.EnvSoundAt fnEnv ((f.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
        (∀ v, (dimBounds v).isSome = true →
          v ∈ ((f.outputs.head?.map (·.dims)).getD []) ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) →
        ∀ (d : Nat) (ivS ivO : IntervalExpr),
          sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
          evalIntervalBounds fnEnv curEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO)) ∧
    (isPureExprList sf.scalars = true ∧ exprHasNoBufFieldList sf.scalars = true ∧
      ∀ v, exprMentionsVarList v sf.scalars = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
    (∀ opId origScalars attrs, f.kind = .call opId origScalars attrs →
      sf.scalars.length = origScalars.length ∧
      ∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
        san'.Extends sanFull →
        sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
        sf.scalars.mapM (evalPureInt fnEnv curEnv) = origScalars.mapM (evalPureInt fnEnv rootEnv)) ∧
    (∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
      (∀ sinp ∈ sf.inputs, ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e ∧ isCopyPointExpr e = true) ∧
      (isPadded = true →
        ∃ srcInp padInp sb, sf.inputs = [srcInp, padInp] ∧
          spec.findBuffer? srcInp.orig.buffer = some sb ∧
          srcInp.bounds.length = sb.dims.length) ∧
      (isPadded = false → ∀ o db, f.outputs = [o] → o.buffer ∈ spec.outputs →
        spec.findBuffer? o.buffer = some db →
        (∀ sinp ∈ sf.inputs, ∀ ib, spec.findBuffer? sinp.orig.buffer = some ib →
          sinp.bounds.length = ib.dims.length) ∧
        ∃ cov, sf.extCover? = some cov ∧
          classifyExtOutputCopy o db.dims.length (sf.inputs.map SanitizedFuncInput.toFuncInput) = some cov)) := by
  unfold sanitizeFuncRaw at h; set outDims := (f.outputs.head?.map (·.dims)).getD []
  split_ok h : sanitizeFuncInputs san outDims f.inputs => ⟨sInps, san₁⟩, hInps
  obtain ⟨hwf₁, hext₁, hLenInps, hInpsP⟩ := sanitizeFuncInputs_props hv hf hwf hInit (fun _ hm => hm) hInps
  cases hk : f.kind with
  | call opId scalars attrs =>
    simp only [hk] at h; split_ok h : sanitizeExprList san₁ [] scalars => ⟨sScalars, san₂⟩, hSc; peel_monad at h; rcases h with ⟨rfl, rfl⟩
    have hBL : sched.baseVarId ≤ san₁.initVarId := hext₁.init_eq.symm ▸ base_le_init hv hInit
    have hScBase : ∀ v, exprMentionsVarList v scalars = true → v.id < sched.baseVarId := fun v hv' => by
      have := Nat.le_trans (func_callScalars_mentions_le hk hv') (mem_funcs_le_specMaxVarId hf); rw [hv.baseVarId_eq]; omega
    have hScV : ∀ v, exprMentionsVarList v scalars = true → v.id < san₁.initVarId := fun v hv' => Nat.lt_of_lt_of_le (hScBase v hv') hBL
    obtain ⟨hwf₂, hext₂, _, hpSc, hvsSc⟩ := sanitizeExprList_props scalars hwf₁ hScV hSc
    obtain ⟨hLenSc, hEvSc⟩ := sanitizeExprList_len_eval hwf₁ hScV hSc
    exact ⟨hwf₂, hext₁.trans hext₂, rfl, hLenInps, fun i sinp inp hgi hgo => sanInp_mono (.refl _) hext₂ (hInpsP i sinp inp hgi hgo),
      sanPureOk_mono hext₁ (.refl _) (sanPureOk_of_step hpSc (sanitizeExprList_noBufField _ hSc) hScBase hvsSc),
      (fun _ _ _ hck => by cases hck; exact ⟨hLenSc, fun hEF hS => hEvSc hEF hS⟩), fun _ _ hcp => by cases hcp⟩
  | copy copyOp isPadded =>
    simp only [hk] at h; split at h; · simp at h
    rename_i hNoBadPt
    have hPtsOk : ∀ sinp ∈ sInps, ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e ∧ isCopyPointExpr e = true := by
      intro sinp hsinp iv hiv; have h1 := (by simpa using hNoBadPt : ∀ s ∈ sInps, ∀ j ∈ s.bounds, _) sinp hsinp iv hiv
      cases hm1 : iv.min with | none => simp [hm1] at h1 | some e₁ =>
      cases hm2 : iv.max with | none => simp [hm1, hm2] at h1 | some e₂ =>
      simp [hm1, hm2] at h1; exact ⟨e₁, rfl, by rw [← exprBeq_eq_true_imp h1.1], h1.2⟩
    cases isPadded with
    | true =>
      simp only [↓reduceIte] at h
      match hsi : sInps with
      | [s0, s1] =>
        cases hfb : spec.findBuffer? s0.orig.buffer with | none => simp [hfb] at h | some sb =>
        simp only [hfb] at h; split at h; · simp at h
        rename_i hLenEq; simp_bool at hLenEq; peel_monad at h; rcases h with ⟨rfl, rfl⟩
        exact ⟨hwf₁, hext₁, rfl, hLenInps, hInpsP, ⟨rfl, rfl, by simp [exprMentionsVarList]⟩,
          (fun _ _ _ hc => by cases hc), fun _ _ hck => by cases hck; exact ⟨hPtsOk, fun _ => ⟨s0, s1, sb, rfl, hfb, not_not.mp hLenEq⟩, fun hf' => by simp at hf'⟩⟩
      | [] | [_] | _ :: _ :: _ :: _ => simp at h
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at h
      match hfOut : f.outputs with
      | [o] =>
        simp only [hfOut] at h
        by_cases hoExt : o.buffer ∈ spec.outputs
        · simp only [hoExt, ↓reduceIte] at h; split at h; · simp at h
          rename_i hRankOk
          cases hfbO : spec.findBuffer? o.buffer with | none => simp [hfbO] at h | some db =>
          simp only [hfbO] at h; cases hCov : classifyExtOutputCopy o db.dims.length (sInps.map SanitizedFuncInput.toFuncInput) with | none => simp [hCov] at h | some cov =>
          simp only [hCov] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩
          refine ⟨hwf₁, hext₁, rfl, hLenInps, hInpsP, ⟨rfl, rfl, by simp [exprMentionsVarList]⟩, (fun _ _ _ hc => by cases hc), ?_⟩
          intro _ _ hck; cases hck; refine ⟨hPtsOk, fun hf' => by simp at hf', fun _ o' db' ho' _ hdb' => ?_⟩
          simp only [List.cons.injEq, and_true] at ho'; subst ho'; rw [hfbO] at hdb'; cases hdb'
          exact ⟨fun sinp hsinp ib hib => by have h1 := (by simpa using hRankOk : ∀ s ∈ sInps, _) sinp hsinp; rw [hib] at h1; exact beq_iff_eq.mp (by simpa using h1), cov, rfl, hCov⟩
        · simp only [hoExt, ↓reduceIte] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩
          exact ⟨hwf₁, hext₁, rfl, hLenInps, hInpsP, ⟨rfl, rfl, by simp [exprMentionsVarList]⟩, (fun _ _ _ hc => by cases hc),
            fun _ _ hck => by cases hck; exact ⟨hPtsOk, fun hf' => by simp at hf',
              fun _ o' _ ho' hoMem _ => by simp only [List.cons.injEq, and_true] at ho'; subst ho'; exact absurd hoMem hoExt⟩⟩
      | [] | _ :: _ :: _ => simp [hfOut] at h

theorem sanitizeFuncs_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) :
    ∀ {fs : List Func} {san san' : Sanitizer} {sfs : List SanitizedFunc},
      san.WellFormed → san.initVarId = sched.nextVarId →
      (∀ f ∈ fs, f ∈ spec.funcs) →
      sanitizeFuncs spec san fs = .ok (sfs, san') →
      san'.WellFormed ∧ san.Extends san' ∧
      sfs.length = fs.length ∧
      sfs.map (fun sf => sf.orig.id) = fs.map (·.id) ∧
      ∀ (j : Nat) (sf : SanitizedFunc) (f : Func),
        sfs[j]? = some sf → fs[j]? = some f →
        sf.orig = f ∧
        sf.inputs.length = f.inputs.length ∧
        (∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
          sf.inputs[i]? = some sinp → f.inputs[i]? = some inp →
          sinp.orig = inp ∧
          sinp.bounds.length = inp.bounds.length ∧
          sinp.inputCrop.length = inp.inputCrop.length ∧
          sinp.outputCrop.length = inp.outputCrop.length ∧
          sinp.outputSlice.length = inp.outputSlice.length ∧
          (∀ (d : Nat), (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome) ∧
          (∀ iv ∈ sinp.bounds,
            (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
              ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
                (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
            (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
              ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
                (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
          (∀ iv ∈ sinp.inputCrop,
            (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
              ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
                (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
            (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
              ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
                (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
          (∀ iv ∈ sinp.outputCrop,
            (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
              ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
                (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
            (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
              ∀ v, exprMentionsVar v e = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
                (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))) ∧
          (isPureExprOptList sinp.outputSlice = true ∧ exprHasNoBufFieldOptList sinp.outputSlice = true ∧
            ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
          (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
            san'.Extends sanFull →
            sanFull.EnvSoundAt fnEnv ((f.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
            evalPureBox fnEnv curEnv sinp.bounds = evalPureBox fnEnv rootEnv inp.bounds) ∧
          (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
            san'.Extends sanFull →
            sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
            evalPureBox fnEnv curEnv sinp.inputCrop = evalPureBox fnEnv rootEnv inp.inputCrop ∧
            evalPureBox fnEnv curEnv sinp.outputCrop = evalPureBox fnEnv rootEnv inp.outputCrop ∧
            evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice =
              evalOptIntExprList fnEnv (fun _ => false) rootEnv {} inp.outputSlice ∧
            (∀ (d : Nat) (icS icO : IntervalExpr),
              sinp.inputCrop[d]? = some icS → inp.inputCrop[d]? = some icO →
              icS.min.isSome = icO.min.isSome ∧ icS.max.isSome = icO.max.isSome ∧
              evalPureInterval fnEnv curEnv icS = evalPureInterval fnEnv rootEnv icO) ∧
            isPureExprOptList inp.outputSlice = true ∧
      ∀ iv ∈ inp.outputCrop,
        (∀ e, iv.min = some e → isPureExpr e = true) ∧
        (∀ e, iv.max = some e → isPureExpr e = true)) ∧
          (∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env}
              {dimBounds : Var → Option Interval},
            san'.Extends sanFull →
            sanFull.EnvSoundAt fnEnv ((f.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
            (∀ v, (dimBounds v).isSome = true →
              v ∈ ((f.outputs.head?.map (·.dims)).getD []) ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) →
            ∀ (d : Nat) (ivS ivO : IntervalExpr),
              sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
              evalIntervalBounds fnEnv curEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO)) ∧
        (isPureExprList sf.scalars = true ∧ exprHasNoBufFieldList sf.scalars = true ∧
          ∀ v, exprMentionsVarList v sf.scalars = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san'.replacements)) ∧
        (∀ opId origScalars attrs, f.kind = .call opId origScalars attrs →
          sf.scalars.length = origScalars.length ∧
          ∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
            san'.Extends sanFull →
            sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
            sf.scalars.mapM (evalPureInt fnEnv curEnv) = origScalars.mapM (evalPureInt fnEnv rootEnv)) ∧
        (∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
          (∀ sinp ∈ sf.inputs, ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e ∧ isCopyPointExpr e = true) ∧
          (isPadded = true →
            ∃ srcInp padInp sb, sf.inputs = [srcInp, padInp] ∧
              spec.findBuffer? srcInp.orig.buffer = some sb ∧
              srcInp.bounds.length = sb.dims.length) ∧
          (isPadded = false → ∀ o db, f.outputs = [o] → o.buffer ∈ spec.outputs →
            spec.findBuffer? o.buffer = some db →
            (∀ sinp ∈ sf.inputs, ∀ ib, spec.findBuffer? sinp.orig.buffer = some ib →
              sinp.bounds.length = ib.dims.length) ∧
            ∃ cov, sf.extCover? = some cov ∧
              classifyExtOutputCopy o db.dims.length (sf.inputs.map SanitizedFuncInput.toFuncInput) = some cov))
  | [], _, _, _, hwf, _, _, h => by simp only [sanitizeFuncs] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, rfl, fun _ _ _ h1 => by simp at h1⟩
  | f :: rest, _, _, _, hwf, hInit, hFs, h => by
    simp only [sanitizeFuncs] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
    obtain ⟨hwf₁, hext₁, hOrig, hLenI, hInpsP, hScSafe, hCallP, hCopyP⟩ := sanitizeFuncRaw_props hv hwf hInit (hFs f List.mem_cons_self) h1
    obtain ⟨hwf₂, hext₂, hLenR, hMapR, hRestP⟩ := sanitizeFuncs_props hv hwf₁ (hext₁.init_eq.trans hInit) (fun g hg => hFs g (.tail _ hg)) h2
    refine ⟨hwf₂, hext₁.trans hext₂, by simp [hLenR], by simp [hOrig, hMapR], fun j sf' f' hgj hgf => ?_⟩
    cases j with
    | zero =>
      simp at hgj hgf; subst hgj; subst hgf
      exact ⟨hOrig, hLenI, fun i sinp inp hgi hgo => sanInp_mono (.refl _) hext₂ (hInpsP i sinp inp hgi hgo),
        sanPureOk_mono (.refl _) hext₂ hScSafe, fun op sc at' hck => let ⟨hl, hev⟩ := hCallP op sc at' hck; ⟨hl, fun hEF hS => hev (hext₂.trans hEF) hS⟩, hCopyP⟩
    | succ j' =>
      obtain ⟨r1, r2, r3, r4, r5, r6⟩ := hRestP j' sf' f' hgj hgf
      exact ⟨r1, r2, fun i sinp inp hgi hgo => sanInp_mono hext₁ (.refl _) (r3 i sinp inp hgi hgo), sanPureOk_mono hext₁ (.refl _) r4, r5, r6⟩

end Slinky.Builder
