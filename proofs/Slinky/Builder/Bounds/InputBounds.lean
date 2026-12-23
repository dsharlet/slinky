/-
Soundness and monotonicity of boundsOfIntervalWithCrop, computeInputBounds, boxUnion, and dropSlicedCoords.
-/

module

public import Slinky.Builder.Bounds.RawBounds

@[expose] public section

namespace Slinky.Builder

/-! ### Shared Interval, Crop, Guard, and Fold Helpers -/

section Helpers
variable {fnEnv : PureExprEnv} {ρ : Env}

private theorem optEndpointEval_isSome {e? : Option Expr} {v? : Option Int}
    (h : OptEndpointEval fnEnv ρ e? v?) : e?.isSome = v?.isSome := by
  cases e? <;> cases v? <;> simp [OptEndpointEval] at h ⊢

private theorem optEndpoint_bound_of_eval {e? : Option Expr} {v? : Option Int} {P : Int → Prop}
    (he : OptEndpointEval fnEnv ρ e? v?)
    (hP : ∀ e v, e? = some e → evalPureInt fnEnv ρ e = .ok v → P v) :
    ∀ v, v? = some v → P v := by
  intro v hv; subst hv; cases e? with | none => exact he.elim | some e => exact hP e v rfl he

private theorem intersect_isSome {a b : IntervalExpr} {ra rb : Option Int × Option Int}
    (ha1 : a.min.isSome = ra.1.isSome) (ha2 : a.max.isSome = ra.2.isSome)
    (hb1 : b.min.isSome = rb.1.isSome) (hb2 : b.max.isSome = rb.2.isSome) :
    (IntervalExpr.intersect a b).min.isSome = (optIntervalIntersect ra rb).1.isSome ∧
    (IntervalExpr.intersect a b).max.isSome = (optIntervalIntersect ra rb).2.isSome := by
  rcases a with ⟨a1, a2⟩; rcases b with ⟨b1, b2⟩; rcases ra with ⟨ra1, ra2⟩; rcases rb with ⟨rb1, rb2⟩
  exact ⟨by cases a1 <;> cases b1 <;> cases ra1 <;> cases rb1 <;> simp_all [IntervalExpr.intersect, optIntervalIntersect],
         by cases a2 <;> cases b2 <;> cases ra2 <;> cases rb2 <;> simp_all [IntervalExpr.intersect, optIntervalIntersect]⟩

private theorem cropRaw_raw_safe {okVar : Var → Prop} {dimEnv : List (Var × IntervalExpr)}
    {iv : IntervalExpr} {crop? : Option IntervalExpr}
    (hDim : ∀ p ∈ dimEnv, IntervalSafe okVar p.2) (hNodup : (dimEnv.map Prod.fst).Nodup)
    (hivPure : (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hivVars : (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → (dimEnvLookup dimEnv v).isSome = false → okVar v) ∧
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → (dimEnvLookup dimEnv v).isSome = false → okVar v))
    (hCrop : ∀ ic, crop? = some ic → IntervalSafe okVar ic) :
    IntervalSafe okVar (cropRawInterval
      ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
       iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩ crop?) := by
  have hLk v iv' h := hDim (v, iv') ((mem_dimEnv_iff_lookup hNodup).mpr h)
  have hRaw : IntervalSafe okVar ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
      iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩ :=
    ⟨fun e' h => by obtain ⟨e, h1, h2⟩ := option_bind_eq_some.mp h
                    exact (rawBoundsOfExpr_safe hLk e (hivPure.1 e h1).1 (hivPure.1 e h1).2 (hivVars.1 e h1)).1 e' h2,
     fun e' h => by obtain ⟨e, h1, h2⟩ := option_bind_eq_some.mp h
                    exact (rawBoundsOfExpr_safe hLk e (hivPure.2 e h1).1 (hivPure.2 e h1).2 (hivVars.2 e h1)).2 e' h2⟩
  cases crop? with
  | none => exact hRaw
  | some ic => simp only [cropRawInterval]; split; exact intervalSafe_intersect hRaw (hCrop ic rfl); exact hRaw

private theorem evalPureInterval_guard {cond : Expr} {res : Int} {iv : IntervalExpr}
    (hivSafe : IntervalSafe (fun _ => True) iv) (hres : evalPureInt fnEnv ρ cond = .ok res) :
    ((res != 0) = false → evalPureInterval fnEnv ρ (guardIntervalByEmpty cond iv) = evalPureInterval fnEnv ρ iv) ∧
    ((res != 0) = true → iv.min.isSome = true ∧ iv.max.isSome = true →
      evalPureInterval fnEnv ρ (guardIntervalByEmpty cond iv) = .ok (some 1, some 0)) := by
  rcases iv with ⟨lo?, hi?⟩; unfold guardIntervalByEmpty; cases lo? <;> cases hi?
  all_goals try exact ⟨fun _ => rfl, by simp⟩
  have h1 := evalPureInt_select (t := .const 1) rfl (hivSafe.1 _ rfl).1 hres
  have h2 := evalPureInt_select (t := .const 0) rfl (hivSafe.2 _ rfl).1 hres
  exact ⟨fun hF => by simp only [evalPureInterval, h1, h2, hF, Bool.false_eq_true, ↓reduceIte],
         fun hT _ => by rw [evalPureInterval_iff]; simp [OptEndpointEval, h1, h2, hT, evalPureInt_const]⟩

private theorem optEndpoint_intersect_bound {op : BinOp} (hop : op = .max ∨ op = .min)
    {a? b? : Option Expr} {vb? vo? : Option Int} {P : Int → Prop}
    (ho : OptEndpointEval fnEnv ρ (match a?, b? with
      | some x, some y => some (.binOp op x y)
      | some x, none => some x | none, some y => some y | none, none => none) vo?)
    (hbPure : ∀ e, b? = some e → isPureExpr e = true)
    (ha : ∀ e v, a? = some e → evalPureInt fnEnv ρ e = .ok v → P v)
    (hbEval : OptEndpointEval fnEnv ρ b? vb?) (hbP : ∀ v, vb? = some v → P v)
    (hComb : ∀ u v, P u → P v → P (evalIntBinOp op u v)) :
    ∀ v, vo? = some v → P v := by
  intro v hv; subst hv
  cases a? <;> cases b? <;> dsimp only [OptEndpointEval] at hbEval ho
  · cases vb? with | none => exact hbEval.elim | some _ => rw [hbEval] at ho; cases ho; exact hbP v rfl
  · exact ha _ v rfl ho
  · obtain ⟨na, nb, hna, hnb, rfl⟩ := evalPureInt_binOp_inv (by rcases hop with rfl | rfl <;> simp) (hbPure _ rfl) ho
    cases vb? with | none => exact hbEval.elim | some _ => rw [hbEval] at hnb; cases hnb; exact hComb na nb (ha _ na rfl hna) (hbP nb rfl)

private theorem evalIntervalBounds_eq_ok_iff {concDim : Var → Option Interval}
    {iv : IntervalExpr} {r : Option Int × Option Int} :
    evalIntervalBounds fnEnv ρ concDim iv = .ok r ↔
      (match iv.min with | some e => ∃ r1, evalExprBounds fnEnv ρ concDim e = .ok r1 ∧ r.1 = r1.1 | none => r.1 = none) ∧
      (match iv.max with | some e => ∃ r2, evalExprBounds fnEnv ρ concDim e = .ok r2 ∧ r.2 = r2.2 | none => r.2 = none) := by
  rcases iv with ⟨min?, max?⟩; rcases r with ⟨r1, r2⟩
  unfold evalIntervalBounds; cases min? <;> cases max? <;> peel_monad <;> grind

private theorem evalCrop_ok {ic : IntervalExpr} {base oi : Option Int × Option Int}
    (h : (do
      let cLo ← match ic.min with | some e => do let v ← evalPureInt fnEnv ρ e; .ok (some v) | none => .ok none
      let cHi ← match ic.max with | some e => do let v ← evalPureInt fnEnv ρ e; .ok (some v) | none => .ok none
      .ok (optIntervalIntersect base (cLo, cHi))) = .ok oi) :
    ∃ rCrop, evalPureInterval fnEnv ρ ic = .ok rCrop ∧ oi = optIntervalIntersect base rCrop := by
  rcases ic with ⟨lo?, hi?⟩; cases lo? <;> cases hi? <;> peel_monad at h <;> grind [evalPureInterval_iff]

private theorem mem_of_mem_zipIdx {α : Type} {xs : List α} {a : α} {d : Nat} (h : (a, d) ∈ xs.zipIdx) : a ∈ xs := by
  obtain ⟨k, hk, hget⟩ := List.getElem_of_mem h; simp at hk
  rw [List.getElem_zipIdx] at hget; cases hget; exact List.getElem_mem hk

private theorem foldl_rel {α₁ α₂ β : Type} (R : α₁ → α₂ → Prop) (f₁ : α₁ → β → α₁) (f₂ : α₂ → β → α₂) :
    ∀ (xs : List β) (a₁ : α₁) (a₂ : α₂), R a₁ a₂ → (∀ x y b, R x y → b ∈ xs → R (f₁ x b) (f₂ y b)) →
      R (xs.foldl f₁ a₁) (xs.foldl f₂ a₂)
  | [], _, _, hInit, _ => hInit
  | b :: bs, a₁, a₂, hInit, hStep =>
    foldl_rel R f₁ f₂ bs _ _ (hStep a₁ a₂ b hInit List.mem_cons_self)
      fun x y b' hR hb => hStep x y b' hR (List.mem_cons_of_mem _ hb)

private theorem foldl_inv {α β : Type} (P : α → Prop) (f : α → β → α) (xs : List β) (init : α)
    (hInit : P init) (hStep : ∀ a b, P a → b ∈ xs → P (f a b)) : P (xs.foldl f init) :=
  foldl_rel (fun a _ => P a) f (fun _ _ => ()) xs init () hInit fun a _ b hP hb => hStep a b hP hb

private theorem foldl_zip_rel {α₁ α₂ β γ₁ γ₂ : Type} (R : α₁ → α₂ → Prop)
    (f₁ : α₁ → β × γ₁ → α₁) (f₂ : α₂ → β × γ₂ → α₂) :
    ∀ (bs : List β) (xs : List γ₁) (ys : List γ₂) (a₁ : α₁) (a₂ : α₂),
      xs.length = ys.length → R a₁ a₂ →
      (∀ a₁ a₂ (i : Nat) b x y, R a₁ a₂ → bs[i]? = some b → xs[i]? = some x → ys[i]? = some y →
        R (f₁ a₁ (b, x)) (f₂ a₂ (b, y))) →
      R ((bs.zip xs).foldl f₁ a₁) ((bs.zip ys).foldl f₂ a₂)
  | [], _, _, _, _, _, hInit, _ | _ :: _, [], [], _, _, _, hInit, _ => hInit
  | _ :: _, [], _ :: _, _, _, hLen, _, _ | _ :: _, _ :: _, [], _, _, hLen, _, _ => by simp at hLen
  | b :: bs, x :: xs, y :: ys, a₁, a₂, hLen, hInit, hStep =>
    foldl_zip_rel R f₁ f₂ bs xs ys _ _ (by simpa using hLen) (hStep a₁ a₂ 0 b x y hInit rfl rfl rfl)
      fun a₁ a₂ i b' x' y' hR hb hx hy => hStep a₁ a₂ (i + 1) b' x' y' hR hb hx hy

private theorem foldl_mem_establishes {α β : Type} (Inv Q : α → Prop) (f : α → β → α) (b₀ : β) :
    ∀ (xs : List β) (init : α), b₀ ∈ xs → Inv init → (∀ a b, Inv a → b ∈ xs → Inv (f a b)) →
      (∀ a, Inv a → Q (f a b₀)) → (∀ a b, Inv a → Q a → b ∈ xs → Q (f a b)) → Q (xs.foldl f init)
  | [], _, hb₀, _, _, _, _ => by cases hb₀
  | x :: xs, init, hb₀, hInit, hInv, hEst, hPres =>
    have hInv1 := hInv init x hInit List.mem_cons_self
    match List.mem_cons.mp hb₀ with
    | Or.inl hEq => (foldl_inv (fun a => Inv a ∧ Q a) f xs (f init x) ⟨hInv1, hEq ▸ hEst init hInit⟩
        fun a b ⟨hI, hQ⟩ hb => ⟨hInv a b hI (List.mem_cons_of_mem _ hb), hPres a b hI hQ (List.mem_cons_of_mem _ hb)⟩).2
    | Or.inr hmem => foldl_mem_establishes Inv Q f b₀ xs (f init x) hmem hInv1
        (fun a b ha hb => hInv a b ha (List.mem_cons_of_mem _ hb)) hEst
        (fun a b ha hq hb => hPres a b ha hq (List.mem_cons_of_mem _ hb))

private theorem optUpdate_pres {P : List (Var × IntervalExpr) → Prop} {e : List (Var × IntervalExpr)}
    {ob : BoxExpr} {dv : Var} {od : Nat} (hP : P e)
    (hStep : ∀ iv, ob[od]? = some iv → P (updateDimEnv e dv iv)) :
    P (match ob[od]? with | some iv => updateDimEnv e dv iv | none => e) := by
  cases h : ob[od]? with | none => exact hP | some iv => exact hStep iv h

private theorem collectSymOutputDimEnv_inv (P : List (Var × IntervalExpr) → Prop)
    (f : Func) (slices : List (Option Expr)) (outBoxes : List BoxExpr) (hNil : P [])
    (hStep : ∀ env o ob dv d iv, P env → (o, ob) ∈ f.outputs.zip outBoxes →
      (dv, d) ∈ o.dims.zipIdx → ob[unslicedDim slices d]? = some iv → P (updateDimEnv env dv iv)) :
    P (collectSymOutputDimEnv f slices outBoxes) :=
  foldl_inv P _ _ [] hNil fun env ⟨o, ob⟩ hP hPair =>
    foldl_inv P _ _ env hP fun e ⟨dv, d⟩ hP' hD => optUpdate_pres hP' fun iv hg => hStep e o ob dv d iv hP' hPair hD hg

private theorem collectSymOutputDimEnv_establishes (Inv Q : List (Var × IntervalExpr) → Prop)
    (f : Func) (slices : List (Option Expr)) (outBoxes : List BoxExpr)
    (o₀ : FuncOutput) (ob₀ : BoxExpr) (dv₀ : Var) (d₀ : Nat) (iv₀ : IntervalExpr)
    (hPair₀ : (o₀, ob₀) ∈ f.outputs.zip outBoxes) (hDim₀ : (dv₀, d₀) ∈ o₀.dims.zipIdx)
    (hGet₀ : ob₀[unslicedDim slices d₀]? = some iv₀) (hNil : Inv [])
    (hInv : ∀ env o ob dv d iv, Inv env → (o, ob) ∈ f.outputs.zip outBoxes →
      (dv, d) ∈ o.dims.zipIdx → ob[unslicedDim slices d]? = some iv → Inv (updateDimEnv env dv iv))
    (hEst : ∀ env, Inv env → Q (updateDimEnv env dv₀ iv₀))
    (hPres : ∀ env o ob dv d iv, Inv env → Q env → (o, ob) ∈ f.outputs.zip outBoxes →
      (dv, d) ∈ o.dims.zipIdx → ob[unslicedDim slices d]? = some iv → Q (updateDimEnv env dv iv)) :
    Q (collectSymOutputDimEnv f slices outBoxes) :=
  foldl_mem_establishes Inv Q _ (o₀, ob₀) (f.outputs.zip outBoxes) [] hPair₀ hNil
    (fun env ⟨o, ob⟩ hI hP =>
      foldl_inv Inv _ _ env hI fun e ⟨dv, d⟩ hI' hD => optUpdate_pres hI' fun iv hg => hInv e o ob dv d iv hI' hP hD hg)
    (fun env hI => foldl_mem_establishes Inv Q _ (dv₀, d₀) (o₀.dims.zipIdx) env hDim₀ hI
      (fun e ⟨dv, d⟩ hI' hD => optUpdate_pres hI' fun iv hg => hInv e o₀ ob₀ dv d iv hI' hPair₀ hD hg)
      (fun e hI' => by dsimp only; rw [hGet₀]; exact hEst e hI')
      (fun e ⟨dv, d⟩ hI' hQ hD => optUpdate_pres hQ fun iv hg => hPres e o₀ ob₀ dv d iv hI' hQ hPair₀ hD hg))
    (fun env ⟨o, ob⟩ hI hQ hP => (foldl_inv (fun e => Inv e ∧ Q e) _ _ env ⟨hI, hQ⟩
      fun e ⟨dv, d⟩ ⟨hI', hQ'⟩ hD => optUpdate_pres (P := fun e => Inv e ∧ Q e) ⟨hI', hQ'⟩ fun iv hg =>
        ⟨hInv e o ob dv d iv hI' hP hD hg, hPres e o ob dv d iv hI' hQ' hP hD hg⟩).2)

end Helpers

/-! ### Soundness & Monotonicity of `boundsOfIntervalWithCrop` -/

theorem boundsOfIntervalWithCrop_safe {okVar : Var → Prop}
    {dimEnv : List (Var × IntervalExpr)} {iv : IntervalExpr} {crop? : Option IntervalExpr}
    (hDim : ∀ p ∈ dimEnv, IntervalSafe okVar p.2)
    (hDimNodup : (dimEnv.map Prod.fst).Nodup)
    (hivPure : (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
      ∀ v, exprMentionsVar v e = true → (dimEnvLookup dimEnv v).isSome = false → okVar v) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
      ∀ v, exprMentionsVar v e = true → (dimEnvLookup dimEnv v).isSome = false → okVar v))
    (hCrop : ∀ ic, crop? = some ic → IntervalSafe okVar ic) :
    IntervalSafe okVar (boundsOfIntervalWithCrop dimEnv iv crop?) := by
  have hCropped := cropRaw_raw_safe hDim hDimNodup
    ⟨fun e h => ⟨(hivPure.1 e h).1, (hivPure.1 e h).2.1⟩, fun e h => ⟨(hivPure.2 e h).1, (hivPure.2 e h).2.1⟩⟩
    ⟨fun e h => (hivPure.1 e h).2.2, fun e h => (hivPure.2 e h).2.2⟩ hCrop
  unfold boundsOfIntervalWithCrop; dsimp only
  cases hg : intervalEmptyGuard dimEnv iv with
  | none => exact hCropped
  | some cond => exact intervalSafe_guardIntervalByEmpty (intervalEmptyGuard_safe hDim iv cond hg) hCropped

/-- **Soundness of `boundsOfIntervalWithCrop`** (concise via `evalPureInterval_iff`). -/
theorem boundsOfIntervalWithCrop_sound {fnEnv : PureExprEnv} {ρ ρ' : Env}
    {dimEnv : List (Var × IntervalExpr)} {iv : IntervalExpr} {crop? : Option IntervalExpr}
    (hDimNodup : (dimEnv.map Prod.fst).Nodup)
    (hDimSafe : ∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2)
    (hDimBound : ∀ p ∈ dimEnv,
      ∃ lo hi xv, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧
        ρ' p.1 = some (.int xv) ∧ lo ≤ xv ∧ xv ≤ hi)
    (hAgree : ∀ v, dimEnvLookup dimEnv v = none → ρ' v = ρ v)
    (hivPure : (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    {reqIv cropIv outIv : Option Int × Option Int} {x : Int}
    (hReq : evalPureInterval fnEnv ρ' iv = .ok reqIv)
    (hCropEval : match crop? with
      | some ic => if ic.min.isSome || ic.max.isSome then evalPureInterval fnEnv ρ ic = .ok cropIv else cropIv = (none, none)
      | none => cropIv = (none, none))
    (hCropSafe : ∀ ic, crop? = some ic → IntervalSafe (fun _ => True) ic)
    (hxReq : OptIntervalContains reqIv x)
    (hxCrop : OptIntervalContains cropIv x)
    (hOut : evalPureInterval fnEnv ρ (boundsOfIntervalWithCrop dimEnv iv crop?) = .ok outIv) :
    OptIntervalContains outIv x := by
  have hDimEval : ∀ p ∈ dimEnv, ∃ lo hi, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) :=
    fun p hp => by obtain ⟨lo, hi, _, hev, _, _, _⟩ := hDimBound p hp; exact ⟨lo, hi, hev⟩
  have hDimLkSafe (v : Var) (d : IntervalExpr) (h : dimEnvLookup dimEnv v = some d) :=
    hDimSafe (v, d) ((mem_dimEnv_iff_lookup hDimNodup).mpr h)
  have hDimLkBound (v : Var) (d : IntervalExpr) (h : dimEnvLookup dimEnv v = some d) :
      ∃ oi xv, evalPureInterval fnEnv ρ d = .ok oi ∧ ρ' v = some (.int xv) ∧ OptIntervalContains oi xv := by
    obtain ⟨lo, hi, xv, hev, hρ', h1, h2⟩ := hDimBound (v, d) ((mem_dimEnv_iff_lookup hDimNodup).mpr h)
    exact ⟨(some lo, some hi), xv, hev, hρ', ⟨by grind, by grind⟩⟩
  let raw : IntervalExpr :=
    ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
     iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩
  let cropped := cropRawInterval raw crop?
  have hCroppedSafe : IntervalSafe (fun _ => True) cropped :=
    cropRaw_raw_safe hDimSafe hDimNodup hivPure ⟨fun _ _ _ _ _ => trivial, fun _ _ _ _ _ => trivial⟩ hCropSafe
  have hCroppedEval : evalPureInterval fnEnv ρ cropped = .ok outIv := by
    unfold boundsOfIntervalWithCrop at hOut; dsimp only at hOut
    cases hg : intervalEmptyGuard dimEnv iv with
    | none => simpa [hg] using hOut
    | some cond =>
      simp only [hg] at hOut; have hge := intervalEmptyGuard_eval hDimSafe hDimEval (iv := iv)
      rw [hg] at hge; obtain ⟨res, hres, hiff⟩ := hge
      have hresF : (res != 0) = false := by
        cases hb : (res != 0) with | false => rfl | true =>
        obtain ⟨v, div, _, _, hmem, _, hev, _⟩ := hiff.mp hb
        obtain ⟨_, _, _, hev', _, _, _⟩ := hDimBound (v, div) hmem; rw [hev'] at hev; simp at hev; omega
      rwa [(evalPureInterval_guard hCroppedSafe hres).1 hresF] at hOut
  have hReqIff := (evalPureInterval_iff fnEnv ρ' iv reqIv.1 reqIv.2).mp hReq
  have hRawMin eLo lo (hmin : raw.min = some eLo) (hlo : evalPureInt fnEnv ρ eLo = .ok lo) : lo ≤ x := by
    obtain ⟨e, h1, h2⟩ := option_bind_eq_some.mp hmin
    cases hr1 : reqIv.1 with | none => rw [h1, hr1] at hReqIff; exact hReqIff.1.elim | some vx =>
    rw [h1, hr1] at hReqIff; have := hxReq.1 vx hr1
    have hB := rawBoundsOfExpr_sound hDimLkSafe hDimLkBound hAgree e (hivPure.1 e h1).1 (hivPure.1 e h1).2 hReqIff.1
    have := hB.1 eLo lo h2 hlo; omega
  have hRawMax eHi hi (hmax : raw.max = some eHi) (hhi : evalPureInt fnEnv ρ eHi = .ok hi) : x ≤ hi := by
    obtain ⟨e, h1, h2⟩ := option_bind_eq_some.mp hmax
    cases hr2 : reqIv.2 with | none => rw [h1, hr2] at hReqIff; exact hReqIff.2.elim | some vx =>
    rw [h1, hr2] at hReqIff; have := hxReq.2 vx hr2
    have hB := rawBoundsOfExpr_sound hDimLkSafe hDimLkBound hAgree e (hivPure.2 e h1).1 (hivPure.2 e h1).2 hReqIff.2
    have := hB.2 eHi hi h2 hhi; omega
  have hOutIff := (evalPureInterval_iff fnEnv ρ cropped outIv.1 outIv.2).mp hCroppedEval
  have hRawCase (hEq : cropped = raw) : OptIntervalContains outIv x := by
    rw [hEq] at hOutIff; exact ⟨optEndpoint_bound_of_eval hOutIff.1 hRawMin, optEndpoint_bound_of_eval hOutIff.2 hRawMax⟩
  cases crop? with
  | none => exact hRawCase rfl
  | some ic =>
    by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
    · simp only [hnt, ↓reduceIte] at hCropEval
      have hCropIff := (evalPureInterval_iff fnEnv ρ ic cropIv.1 cropIv.2).mp hCropEval
      have hicSafe := hCropSafe ic rfl
      simp only [cropped, cropRawInterval, hnt, ↓reduceIte, IntervalExpr.intersect] at hOutIff
      exact ⟨optEndpoint_intersect_bound (Or.inl rfl) hOutIff.1 (fun e he => (hicSafe.1 e he).1)
               hRawMin hCropIff.1 hxCrop.1 (fun _ _ _ _ => by simp [evalIntBinOp]; omega),
             optEndpoint_intersect_bound (Or.inr rfl) hOutIff.2 (fun e he => (hicSafe.2 e he).1)
               hRawMax hCropIff.2 hxCrop.2 (fun _ _ _ _ => by simp [evalIntBinOp]; omega)⟩
    · exact hRawCase (by simp [cropped, cropRawInterval, hnt])

/-- **Monotonicity of `boundsOfIntervalWithCrop` against `Correctness.evalIntervalBounds`**
    (handling both non-empty and empty dimensions cleanly!). -/
theorem boundsOfIntervalWithCrop_mono {fnEnv : PureExprEnv} {ρ : Env}
    {dimEnv : List (Var × IntervalExpr)} {concDimBounds : Var → Option Interval}
    {iv : IntervalExpr} {crop? : Option IntervalExpr}
    (hDimNodup : (dimEnv.map Prod.fst).Nodup)
    (hDimSafe : ∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2)
    (hDom : ∀ v, (dimEnvLookup dimEnv v).isSome = (concDimBounds v).isSome)
    (hDimRel : ∀ p ∈ dimEnv, ∃ lo₁ hi₁,
      evalPureInterval fnEnv ρ p.2 = .ok (some lo₁, some hi₁) ∧
      ∀ ivC, concDimBounds p.1 = some ivC →
        OptIntervalSubset (some lo₁, some hi₁) (some ivC.min, some ivC.max))
    (hivPure : (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    {rBase rCrop : Option Int × Option Int}
    (hBase : evalIntervalBounds fnEnv ρ concDimBounds iv = .ok rBase)
    (hCropEval : match crop? with
      | some ic => if ic.min.isSome || ic.max.isSome then evalPureInterval fnEnv ρ ic = .ok rCrop else rCrop = (none, none)
      | none => rCrop = (none, none))
    {lc hc : Int}
    (hTarget : OptIntervalSubset (match crop? with
      | some ic => if ic.min.isSome || ic.max.isSome then optIntervalIntersect rBase rCrop else rBase
      | none => rBase) (some lc, some hc))
    (hCropSafe : ∀ ic, crop? = some ic → IntervalSafe (fun _ => True) ic) :
    ∃ r₁, evalPureInterval fnEnv ρ (boundsOfIntervalWithCrop dimEnv iv crop?) = .ok r₁ ∧
      OptIntervalSubset r₁ (some lc, some hc) := by
  have hDimEval : ∀ p ∈ dimEnv, ∃ lo hi, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) :=
    fun p hp => by obtain ⟨lo, hi, hev, _⟩ := hDimRel p hp; exact ⟨lo, hi, hev⟩
  have hDimLkSafe (v : Var) (d : IntervalExpr) (h : dimEnvLookup dimEnv v = some d) :=
    hDimSafe (v, d) ((mem_dimEnv_iff_lookup hDimNodup).mpr h)
  have hDimBnd (v : Var) (ivE : IntervalExpr) (hlk : dimEnvLookup dimEnv v = some ivE) : isBoundedInterval ivE = true := by
    obtain ⟨lo, hi, hev⟩ := hDimEval (v, ivE) ((mem_dimEnv_iff_lookup hDimNodup).mpr hlk)
    have hiff := (evalPureInterval_iff fnEnv ρ ivE (some lo) (some hi)).mp hev
    simp [isBoundedInterval, optEndpointEval_isSome hiff.1, optEndpointEval_isSome hiff.2]
  let raw : IntervalExpr :=
    ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
     iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩
  let cropped := cropRawInterval raw crop?
  have hBaseIff := evalIntervalBounds_eq_ok_iff.mp hBase
  have hRawShape : raw.min.isSome = rBase.1.isSome ∧ raw.max.isSome = rBase.2.isSome :=
    ⟨by cases h : iv.min with
        | none => rw [h] at hBaseIff; simp [raw, h, hBaseIff.1]
        | some e1 => rw [h] at hBaseIff; obtain ⟨_, he, hr⟩ := hBaseIff.1; simp [raw, h, hr, (rawBoundsOfExpr_shape hDom hDimBnd e1 he).1],
     by cases h : iv.max with
        | none => rw [h] at hBaseIff; simp [raw, h, hBaseIff.2]
        | some e2 => rw [h] at hBaseIff; obtain ⟨_, he, hr⟩ := hBaseIff.2; simp [raw, h, hr, (rawBoundsOfExpr_shape hDom hDimBnd e2 he).2]⟩
  have hCroppedBounded : cropped.min.isSome = true ∧ cropped.max.isSome = true := by
    obtain ⟨_, _, hEqF⟩ := optIntervalSubset_bounded_of_target hTarget
    cases crop? with
    | none => simp only [cropped, cropRawInterval] at hEqF ⊢; simp [hRawShape, hEqF]
    | some ic =>
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [cropped, cropRawInterval, hnt, ↓reduceIte] at hEqF hCropEval ⊢
        have hC := (evalPureInterval_iff fnEnv ρ ic rCrop.1 rCrop.2).mp hCropEval
        simp [intersect_isSome hRawShape.1 hRawShape.2 (optEndpointEval_isSome hC.1) (optEndpointEval_isSome hC.2), hEqF]
      · simp only [cropped, cropRawInterval, hnt, Bool.false_eq_true, ↓reduceIte] at hEqF ⊢; simp [hRawShape, hEqF]
  have hCroppedSafe : IntervalSafe (fun _ => True) cropped :=
    cropRaw_raw_safe hDimSafe hDimNodup hivPure ⟨fun _ _ _ _ _ => trivial, fun _ _ _ _ _ => trivial⟩ hCropSafe
  let usesVar (v : Var) : Bool :=
    (iv.min.map (exprUsesVarPred (· == v))).getD false || (iv.max.map (exprUsesVarPred (· == v))).getD false
  have hNonEmptyCase
      (hAllNE : ∀ v div lo hi, (v, div) ∈ dimEnv → usesVar v = true →
        evalPureInterval fnEnv ρ div = .ok (some lo, some hi) → lo ≤ hi) :
      ∃ r₁, evalPureInterval fnEnv ρ cropped = .ok r₁ ∧ OptIntervalSubset r₁ (some lc, some hc) := by
    have hRelOf {v ivE ivC} (hu : usesVar v = true) (hlk : dimEnvLookup dimEnv v = some ivE)
        (hconc : concDimBounds v = some ivC) :
        ∃ lo₁ hi₁, evalPureInterval fnEnv ρ ivE = .ok (some lo₁, some hi₁) ∧ ivC.min ≤ lo₁ ∧ lo₁ ≤ hi₁ ∧ hi₁ ≤ ivC.max := by
      have hmem := (mem_dimEnv_iff_lookup hDimNodup).mpr hlk; obtain ⟨lo₁, hi₁, hev, hsub⟩ := hDimRel (v, ivE) hmem
      have hle := hAllNE v ivE lo₁ hi₁ hmem hu hev
      rcases hsub ivC hconc with ⟨_, _, h1, h2, _⟩ | ⟨hloC, hhiC⟩
      · simp at h1 h2; omega
      · obtain ⟨_, hl', hle1⟩ := hloC ivC.min rfl; obtain ⟨_, hh', hle2⟩ := hhiC ivC.max rfl
        simp at hl' hh'; subst hl' hh'; exact ⟨lo₁, hi₁, hev, hle1, hle, hle2⟩
    obtain ⟨sLo, hsLo, hSubLo⟩ : ∃ sLo, OptEndpointEval fnEnv ρ raw.min sLo ∧
        ∀ loB, rBase.1 = some loB → ∃ vLo, sLo = some vLo ∧ loB ≤ vLo := by
      cases h1 : iv.min with
      | none => rw [h1] at hBaseIff; exact ⟨none, by simp [raw, h1, OptEndpointEval], by simp [hBaseIff.1]⟩
      | some e1 =>
        rw [h1] at hBaseIff; obtain ⟨r1, he1, hr1⟩ := hBaseIff.1
        obtain ⟨s1, hs1, hS1, _, hLo1, _, _⟩ := rawBoundsOfExpr_mono hDom hDimLkSafe e1
          (hivPure.1 e1 h1).1 (hivPure.1 e1 h1).2 (fun _ _ _ hv => hRelOf (by simp [usesVar, h1, hv])) he1
        refine ⟨s1.1, by simpa [raw, h1] using ((evalPureInterval_iff ..).mp hs1).1, fun loB hB => ?_⟩
        rw [hr1] at hB
        cases hs : s1.1 with | none => rw [hs, hB] at hS1; simp at hS1 | some vLo => exact ⟨vLo, rfl, hLo1 vLo loB hs hB⟩
    obtain ⟨sHi, hsHi, hSubHi⟩ : ∃ sHi, OptEndpointEval fnEnv ρ raw.max sHi ∧
        ∀ hiB, rBase.2 = some hiB → ∃ vHi, sHi = some vHi ∧ vHi ≤ hiB := by
      cases h2 : iv.max with
      | none => rw [h2] at hBaseIff; exact ⟨none, by simp [raw, h2, OptEndpointEval], by simp [hBaseIff.2]⟩
      | some e2 =>
        rw [h2] at hBaseIff; obtain ⟨r2, he2, hr2⟩ := hBaseIff.2
        obtain ⟨s2, hs2, _, hS2, _, hHi2, _⟩ := rawBoundsOfExpr_mono hDom hDimLkSafe e2
          (hivPure.2 e2 h2).1 (hivPure.2 e2 h2).2 (fun _ _ _ hv => hRelOf (by simp [usesVar, h2, hv])) he2
        refine ⟨s2.2, by simpa [raw, h2] using ((evalPureInterval_iff ..).mp hs2).2, fun hiB hB => ?_⟩
        rw [hr2] at hB
        cases hs : s2.2 with | none => rw [hs, hB] at hS2; simp at hS2 | some vHi => exact ⟨vHi, rfl, hHi2 vHi hiB hs hB⟩
    have hrRaw : evalPureInterval fnEnv ρ raw = .ok (sLo, sHi) := (evalPureInterval_iff ..).mpr ⟨hsLo, hsHi⟩
    have hSubRaw : OptIntervalSubset (sLo, sHi) rBase := Or.inr ⟨hSubLo, hSubHi⟩
    cases crop? with
    | none => exact ⟨(sLo, sHi), hrRaw, optIntervalSubset_trans hSubRaw hTarget⟩
    | some ic =>
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [cropped, cropRawInterval, hnt, ↓reduceIte] at hCropEval hTarget ⊢
        exact ⟨optIntervalIntersect (sLo, sHi) rCrop, evalPureInterval_intersect (hCropSafe ic rfl) hrRaw hCropEval,
          optIntervalSubset_trans (optIntervalIntersect_mono_left hSubRaw) hTarget⟩
      · simp only [cropped, cropRawInterval, hnt, Bool.false_eq_true, ↓reduceIte] at hTarget ⊢
        exact ⟨(sLo, sHi), hrRaw, optIntervalSubset_trans hSubRaw hTarget⟩
  unfold boundsOfIntervalWithCrop; dsimp only
  have hg := intervalEmptyGuard_eval hDimSafe hDimEval (iv := iv)
  cases hguard : intervalEmptyGuard dimEnv iv with
  | none => rw [hguard] at hg; exact hNonEmptyCase fun v div _ _ hmem huse _ => absurd huse (hg v div hmem)
  | some cond =>
    rw [hguard] at hg; obtain ⟨res, hres, hiff⟩ := hg
    by_cases hEmpty : (res != 0) = true
    · exact ⟨(some 1, some 0), (evalPureInterval_guard hCroppedSafe hres).2 hEmpty hCroppedBounded, optIntervalSubset_empty _⟩
    · have hresF : (res != 0) = false := by cases h0 : (res != 0) <;> simp_all
      obtain ⟨r₁, hr₁, hsub₁⟩ := hNonEmptyCase fun v div lo hi hmem huse hev => by
        by_contra hgt; have hT := hiff.mpr ⟨v, div, lo, hi, hmem, huse, hev, by omega⟩; simp [toBool, hresF] at hT
      exact ⟨r₁, ((evalPureInterval_guard hCroppedSafe hres).1 hresF).trans hr₁, hsub₁⟩

/-! ### Top-Level Theorems on `collectSymOutputDimEnv`, `computeInputBounds`, and `boxUnion` -/

theorem collectSymOutputDimEnv_nodup (f : Func) (slices : List (Option Expr)) (outBoxes : List BoxExpr) :
    ((collectSymOutputDimEnv f slices outBoxes).map Prod.fst).Nodup :=
  collectSymOutputDimEnv_inv (fun e => (e.map Prod.fst).Nodup) f slices outBoxes List.nodup_nil
    fun _ _ _ dv _ iv h _ _ _ => updateDimEnv_nodup h dv iv

theorem collectSymOutputDimEnv_safe {okVar : Var → Prop}
    {f : Func} {slices : List (Option Expr)} {outBoxes : List BoxExpr}
    (hBoxes : ∀ ob ∈ outBoxes, BoxSafe okVar ob) :
    ∀ p ∈ collectSymOutputDimEnv f slices outBoxes, IntervalSafe okVar p.2 :=
  collectSymOutputDimEnv_inv (fun e => ∀ p ∈ e, IntervalSafe okVar p.2) f slices outBoxes (by simp)
    fun _ _ _ _ _ _ h hPair _ hget =>
      updateDimEnv_safe h (hBoxes _ (List.of_mem_zip hPair).2 _ (List.mem_of_getElem? hget))

/-- Alignment between symbolic `collectSymOutputDimEnv` and concrete `Correctness.collectOutputDimBounds`. -/
theorem collectSymOutputDimEnv_rel_conc {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {slices : List (Option Expr)}
    {symOutBoxes : List BoxExpr} {concOutBoxes : List Box}
    (hLen : symOutBoxes.length = concOutBoxes.length)
    (hBoxesSafe : ∀ ob ∈ symOutBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesRel : ∀ (j : Nat) (sb : BoxExpr) (cb : Box),
      symOutBoxes[j]? = some sb → concOutBoxes[j]? = some cb →
      sb.length = cb.length ∧
      ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
        sb[d]? = some siv → cb[d]? = some civ →
        ∃ lo hi, evalPureInterval fnEnv ρ siv = .ok (some lo, some hi) ∧
          OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max)) :
    let dimEnv := collectSymOutputDimEnv f slices symOutBoxes
    let concDim := collectOutputDimBounds f slices concOutBoxes
    (∀ v, (dimEnvLookup dimEnv v).isSome = (concDim v).isSome) ∧
    (∀ p ∈ dimEnv, ∃ lo hi,
      evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧
      ∀ ivC, concDim p.1 = some ivC →
        OptIntervalSubset (some lo, some hi) (some ivC.min, some ivC.max)) := by
  let Inv (dimEnv : List (Var × IntervalExpr)) (concDim : Var → Option Interval) : Prop :=
    (dimEnv.map Prod.fst).Nodup ∧ (∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2) ∧
    (∀ v, (dimEnvLookup dimEnv v).isSome = (concDim v).isSome) ∧
    (∀ p ∈ dimEnv, ∃ lo hi, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧
      ∀ ivC, concDim p.1 = some ivC → OptIntervalSubset (some lo, some hi) (some ivC.min, some ivC.max))
  have hStep {env m dv siv civ} (hI : Inv env m) (hsivSafe : IntervalSafe (fun _ => True) siv)
      (hS : ∃ lo hi, evalPureInterval fnEnv ρ siv = .ok (some lo, some hi) ∧
        OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max)) :
      Inv (updateDimEnv env dv siv)
        (let iv' := match m dv with | some prev => Interval.union prev civ | none => civ
         fun v => if v == dv then some iv' else m v) := by
    obtain ⟨hnodup, hsafe, hdom, hrel⟩ := hI; obtain ⟨loS, hiS, hEvS, hSubS⟩ := hS
    refine ⟨updateDimEnv_nodup hnodup dv siv, updateDimEnv_safe hsafe hsivSafe, ?_, ?_⟩
    · intro v; by_cases hvd : v = dv
      · subst hvd; rw [dimEnvLookup_updateDimEnv_same hnodup v siv]; cases dimEnvLookup env v <;> simp
      · simp [dimEnvLookup_updateDimEnv_ne hvd siv, hvd, hdom v]
    · intro ⟨v, iv'⟩ hp; have hlk := (mem_dimEnv_iff_lookup (updateDimEnv_nodup hnodup dv siv)).mp hp
      by_cases hvd : v = dv
      · subst hvd; rw [dimEnvLookup_updateDimEnv_same hnodup v siv] at hlk
        cases hprev : dimEnvLookup env v with
        | none =>
          simp only [hprev, Option.some.injEq] at hlk; subst hlk
          have hmN : m v = none := by have := hdom v; cases hm : m v <;> simp_all
          exact ⟨loS, hiS, hEvS, fun ivC hC => by simp [hmN] at hC; exact hC ▸ hSubS⟩
        | some prev =>
          simp only [hprev, Option.some.injEq] at hlk; subst hlk
          have hmemPrev := (mem_dimEnv_iff_lookup hnodup).mpr hprev
          obtain ⟨loP, hiP, hEvP, hSubP⟩ := hrel (v, prev) hmemPrev
          obtain ⟨prevC, hmS⟩ := Option.isSome_iff_exists.mp (by rw [← hdom v, hprev]; rfl)
          have hEvU := evalPureInterval_emptyAwareIntervalUnion (hsafe _ hmemPrev) hsivSafe hEvP hEvS
          have hSubU := optIntervalEmptyAwareUnion_mono_interval (hSubP prevC hmS) hSubS
          obtain ⟨loU, hiU, hEqU⟩ := optIntervalSubset_bounded_of_target hSubU; rw [hEqU] at hEvU hSubU
          exact ⟨loU, hiU, hEvU, fun ivC hC => by simp [hmS] at hC; exact hC ▸ hSubU⟩
      · rw [dimEnvLookup_updateDimEnv_ne hvd siv] at hlk
        obtain ⟨loP, hiP, hEvP, hSubP⟩ := hrel (v, iv') ((mem_dimEnv_iff_lookup hnodup).mpr hlk)
        exact ⟨loP, hiP, hEvP, fun ivC hC => by simp [hvd] at hC; exact hSubP ivC hC⟩
  have ⟨_, _, hRes1, hRes2⟩ : Inv (collectSymOutputDimEnv f slices symOutBoxes) (collectOutputDimBounds f slices concOutBoxes) := by
    refine foldl_zip_rel Inv _ _ f.outputs symOutBoxes concOutBoxes [] (fun _ => none) hLen
      ⟨List.nodup_nil, by simp, by simp [dimEnvLookup], by simp⟩ fun e m j o sb cb hInv _ hsb hcb => ?_
    obtain ⟨hBoxLen, hBoxDims⟩ := hBoxesRel j sb cb hsb hcb; have hSbSafe := hBoxesSafe sb (List.mem_of_getElem? hsb)
    refine foldl_rel Inv _ _ (o.dims.zipIdx) e m hInv fun e' m' ⟨dv, d⟩ hI _ => ?_
    dsimp only; cases h1 : sb[unslicedDim slices d]? with
    | none => simpa [show cb[unslicedDim slices d]? = none by rw [List.getElem?_eq_none_iff] at h1 ⊢; omega] using hI
    | some siv =>
      have hlt : unslicedDim slices d < cb.length := by have := (List.getElem?_eq_some_iff.mp h1).1; omega
      have h2 : cb[unslicedDim slices d]? = some cb[unslicedDim slices d] := List.getElem?_eq_getElem hlt
      simp only [h2]; exact hStep hI (hSbSafe siv (List.mem_of_getElem? h1)) (hBoxDims _ siv _ h1 h2)
  exact ⟨hRes1, hRes2⟩

/-- **Top-Level Monotonicity of `computeInputBounds`** directly against `Correctness.evalFuncInputBounds`! -/
theorem computeInputBounds_mono {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {inp : FuncInput}
    {symOutBoxes : List BoxExpr} {concOutBoxes : List Box}
    (hLen : symOutBoxes.length = concOutBoxes.length)
    (hBoxesSafe : ∀ ob ∈ symOutBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesRel : ∀ (j : Nat) (sb : BoxExpr) (cb : Box),
      symOutBoxes[j]? = some sb → concOutBoxes[j]? = some cb →
      sb.length = cb.length ∧
      ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
        sb[d]? = some siv → cb[d]? = some civ →
        ∃ lo hi, evalPureInterval fnEnv ρ siv = .ok (some lo, some hi) ∧
          OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max))
    (hBoundsSafe : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hCropSafe : BoxSafe (fun _ => True) inp.inputCrop)
    {concInBox : List (Option Int × Option Int)}
    (hConc : evalFuncInputBounds fnEnv ρ f inp concOutBoxes = .ok concInBox)
    {targetBox : Box}
    (hTarget : ∀ (d : Nat) (oi : Option Int × Option Int) (iv : Interval),
      concInBox[d]? = some oi → targetBox[d]? = some iv →
      OptIntervalSubset oi (some iv.min, some iv.max)) :
    ∀ (d : Nat) (siv : IntervalExpr) (tiv : Interval),
      (computeInputBounds f inp symOutBoxes)[d]? = some siv →
      targetBox[d]? = some tiv →
      ∃ r₁, evalPureInterval fnEnv ρ siv = .ok r₁ ∧
        OptIntervalSubset r₁ (some tiv.min, some tiv.max) := by
  have hNodup := collectSymOutputDimEnv_nodup f inp.outputSlice symOutBoxes
  have hDimSafe := collectSymOutputDimEnv_safe hBoxesSafe (f := f) (slices := inp.outputSlice)
  obtain ⟨hDom, hDimRel⟩ := collectSymOutputDimEnv_rel_conc hLen hBoxesSafe hBoxesRel
  obtain ⟨hConcLen, hConcGet⟩ := list_mapM_except_ok_iff.mp hConc
  intro d siv tiv hsiv htiv
  simp only [computeInputBounds, List.getElem?_map, List.getElem?_zipIdx] at hsiv
  cases hib : inp.bounds[d]? with | none => simp [hib] at hsiv | some ib =>
  simp only [hib, Option.map_some, Option.some.injEq, Nat.zero_add] at hsiv; subst hsiv
  have hdLt : d < concInBox.length := by have := (List.getElem?_eq_some_iff.mp hib).1; simp at hConcLen; omega
  have hoiGet : concInBox[d]? = some concInBox[d] := List.getElem?_eq_getElem hdLt
  have hoiEval := hConcGet d (ib, d) _ (by simp [List.getElem?_zipIdx, hib]) hoiGet
  simp only [bind, Except.bind] at hoiEval
  cases hBase : evalIntervalBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice concOutBoxes) ib with
  | error _ => simp [hBase] at hoiEval | ok rBase =>
  simp only [hBase] at hoiEval; have hSubT := hTarget d _ tiv hoiGet htiv
  cases hic : inp.inputCrop[d]? with
  | none =>
    simp only [hic, Except.ok.injEq] at hoiEval
    exact boundsOfIntervalWithCrop_mono (crop? := none) hNodup hDimSafe hDom hDimRel
      (hBoundsSafe ib (List.mem_of_getElem? hib)) hBase rfl (by rw [hoiEval]; exact hSubT) (by simp)
  | some ic =>
    simp only [hic] at hoiEval
    have ⟨rCrop, hEv, hEq⟩ : ∃ rCrop,
        (if ic.min.isSome || ic.max.isSome then evalPureInterval fnEnv ρ ic = .ok rCrop else rCrop = (none, none)) ∧
        concInBox[d] = (if ic.min.isSome || ic.max.isSome then optIntervalIntersect rBase rCrop else rBase) := by
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [hnt, ↓reduceIte] at hoiEval ⊢; exact evalCrop_ok hoiEval
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hoiEval ⊢; exact ⟨(none, none), rfl, hoiEval.symm⟩
    exact boundsOfIntervalWithCrop_mono (crop? := some ic) (rCrop := rCrop) hNodup hDimSafe hDom hDimRel
      (hBoundsSafe ib (List.mem_of_getElem? hib)) hBase hEv (by dsimp only; rw [← hEq]; exact hSubT)
      (fun _ h => by cases h; exact hCropSafe ic (List.mem_of_getElem? hic))

theorem evalPureBox_getElem?_ok {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {xs : BoxExpr} {ys : List (Option Int × Option Int)},
      evalPureBox fnEnv ρ xs = .ok ys →
      ys.length = xs.length ∧
      ∀ (d : Nat) (iv : IntervalExpr), xs[d]? = some iv →
        ∃ oi, ys[d]? = some oi ∧ evalPureInterval fnEnv ρ iv = .ok oi := by
  intro xs ys h; obtain ⟨hLen, hGet⟩ := evalPureBox_eq_ok_iff.mp h
  refine ⟨hLen, fun d iv hd => ?_⟩
  have hlt : d < ys.length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
  exact ⟨ys[d], List.getElem?_eq_getElem hlt, hGet d iv _ hd (List.getElem?_eq_getElem hlt)⟩

private theorem boxBinOp_sound {fnEnv : PureExprEnv} {ρ : Env}
    {op : IntervalExpr → IntervalExpr → IntervalExpr}
    {a b : BoxExpr} {va vb vr : List (Option Int × Option Int)} {c : Coord}
    (ha : evalPureBox fnEnv ρ a = .ok va) (hb : evalPureBox fnEnv ρ b = .ok vb)
    (hr : evalPureBox fnEnv ρ ((List.range (max a.length b.length)).map fun d =>
      match a[d]?, b[d]? with
      | some ia, some ib => op ia ib | some ia, none => ia
      | none, some ib => ib | none, none => IntervalExpr.all) = .ok vr)
    (hOnlyA : ∀ d ia oiA, a[d]? = some ia → b[d]? = none → va[d]? = some oiA → OptIntervalContains oiA (c.getD d 0))
    (hOnlyB : ∀ d ib oiB, a[d]? = none → b[d]? = some ib → vb[d]? = some oiB → OptIntervalContains oiB (c.getD d 0))
    (hBoth : ∀ d ia ib oiA oiB oiR, a[d]? = some ia → b[d]? = some ib →
      va[d]? = some oiA → vb[d]? = some oiB → evalPureInterval fnEnv ρ ia = .ok oiA →
      evalPureInterval fnEnv ρ ib = .ok oiB → evalPureInterval fnEnv ρ (op ia ib) = .ok oiR →
      OptIntervalContains oiR (c.getD d 0)) :
    MathBuf.CoordInOptBox vr c := by
  obtain ⟨_, hA⟩ := evalPureBox_getElem?_ok ha; obtain ⟨_, hB⟩ := evalPureBox_getElem?_ok hb
  obtain ⟨hLR, hR⟩ := evalPureBox_eq_ok_iff.mp hr; intro d lo? hi? hd
  have hlt : d < max a.length b.length := by have := (List.getElem?_eq_some_iff.mp hd).1; simp at hLR; omega
  have hevR := hR d (match a[d]?, b[d]? with
      | some ia, some ib => op ia ib | some ia, none => ia | none, some ib => ib | none, none => IntervalExpr.all)
    (lo?, hi?) (by simp [List.getElem?_range hlt]) hd
  change OptIntervalContains (lo?, hi?) (c.getD d 0)
  cases h1 : a[d]? <;> cases h2 : b[d]? <;> simp only [h1, h2] at hevR
  · simp at h1 h2; omega
  · obtain ⟨oiB, hB', hEvB⟩ := hB d _ h2; rw [hEvB] at hevR; rw [← Except.ok.inj hevR]; exact hOnlyB d _ oiB h1 h2 hB'
  · obtain ⟨oiA, hA', hEvA⟩ := hA d _ h1; rw [hEvA] at hevR; rw [← Except.ok.inj hevR]; exact hOnlyA d _ oiA h1 h2 hA'
  · obtain ⟨oiA, hA', hEvA⟩ := hA d _ h1; obtain ⟨oiB, hB', hEvB⟩ := hB d _ h2
    exact hBoth d _ _ oiA oiB (lo?, hi?) h1 h2 hA' hB' hEvA hEvB hevR

theorem boxUnion_sound_left {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {va vb vu : List (Option Int × Option Int)}
    (hLen : b.length ≤ a.length)
    (haSafe : BoxSafe (fun _ => True) a) (hbSafe : BoxSafe (fun _ => True) b)
    (ha : evalPureBox fnEnv ρ a = .ok va) (hb : evalPureBox fnEnv ρ b = .ok vb)
    (hu : evalPureBox fnEnv ρ (boxUnion a b) = .ok vu)
    {c : Coord} (hc : MathBuf.CoordInOptBox va c) :
    MathBuf.CoordInOptBox vu c :=
  boxBinOp_sound ha hb hu (fun d _ oiA _ _ hA => hc d oiA.1 oiA.2 hA)
    (fun _ _ _ h1 h2 _ => by have := (List.getElem?_eq_some_iff.mp h2).1; rw [List.getElem?_eq_none_iff] at h1; omega)
    (fun d ia ib oiA _ _ h1 h2 hA _ hEvA hEvB hEvU => by
      have hU := evalPureInterval_emptyAwareIntervalUnion (haSafe ia (List.mem_of_getElem? h1))
        (hbSafe ib (List.mem_of_getElem? h2)) hEvA hEvB
      rw [hU] at hEvU; cases hEvU; exact optIntervalEmptyAwareUnion_contains_left (hc d oiA.1 oiA.2 hA))

theorem boxUnion_sound_right {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {va vb vu : List (Option Int × Option Int)}
    (hLen : a.length ≤ b.length)
    (haSafe : BoxSafe (fun _ => True) a) (hbSafe : BoxSafe (fun _ => True) b)
    (ha : evalPureBox fnEnv ρ a = .ok va) (hb : evalPureBox fnEnv ρ b = .ok vb)
    (hu : evalPureBox fnEnv ρ (boxUnion a b) = .ok vu)
    {c : Coord} (hc : MathBuf.CoordInOptBox vb c) :
    MathBuf.CoordInOptBox vu c :=
  boxBinOp_sound ha hb hu
    (fun _ _ _ h1 h2 _ => by have := (List.getElem?_eq_some_iff.mp h1).1; rw [List.getElem?_eq_none_iff] at h2; omega)
    (fun d _ oiB _ _ hB => hc d oiB.1 oiB.2 hB)
    (fun d ia ib _ oiB _ h1 h2 _ hB hEvA hEvB hEvU => by
      have hU := evalPureInterval_emptyAwareIntervalUnion (haSafe ia (List.mem_of_getElem? h1))
        (hbSafe ib (List.mem_of_getElem? h2)) hEvA hEvB
      rw [hU] at hEvU; cases hEvU; exact optIntervalEmptyAwareUnion_contains_right (hc d oiB.1 oiB.2 hB))

theorem boxUnion_mono_bounded {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {targetBox : Box}
    (haSafe : BoxSafe (fun _ => True) a) (hbSafe : BoxSafe (fun _ => True) b)
    (hA : ∀ (d : Nat) (ia : IntervalExpr) (tiv : Interval),
      a[d]? = some ia → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ia = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max))
    (hB : ∀ (d : Nat) (ib : IntervalExpr) (tiv : Interval),
      b[d]? = some ib → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ib = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max)) :
    ∀ (d : Nat) (iu : IntervalExpr) (tiv : Interval),
      (boxUnion a b)[d]? = some iu → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ iu = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max) := by
  intro d iu tiv hiu htiv
  have hlt : d < max a.length b.length := by have := (List.getElem?_eq_some_iff.mp hiu).1; simpa [boxUnion] using this
  simp only [boxUnion, List.getElem?_map, List.getElem?_range hlt, Option.map_some, Option.some.injEq] at hiu; subst hiu
  cases h1 : a[d]? <;> cases h2 : b[d]?
  · simp at h1 h2; omega
  · exact hB d _ tiv h2 htiv
  · exact hA d _ tiv h1 htiv
  · obtain ⟨oiA, hevA, hsubA⟩ := hA d _ tiv h1 htiv; obtain ⟨oiB, hevB, hsubB⟩ := hB d _ tiv h2 htiv
    exact ⟨optIntervalEmptyAwareUnion oiA oiB,
      evalPureInterval_emptyAwareIntervalUnion (haSafe _ (List.mem_of_getElem? h1))
        (hbSafe _ (List.mem_of_getElem? h2)) hevA hevB,
      optIntervalEmptyAwareUnion_subset_bounded hsubA hsubB⟩

theorem boxIntersect_sound {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {va vb vi : List (Option Int × Option Int)}
    (hbSafe : BoxSafe (fun _ => True) b)
    (ha : evalPureBox fnEnv ρ a = .ok va) (hb : evalPureBox fnEnv ρ b = .ok vb)
    (hi : evalPureBox fnEnv ρ (boxIntersect a b) = .ok vi)
    {c : Coord} (hcA : MathBuf.CoordInOptBox va c) (hcB : MathBuf.CoordInOptBox vb c) :
    MathBuf.CoordInOptBox vi c :=
  boxBinOp_sound ha hb hi (fun d _ oiA _ _ hA => hcA d oiA.1 oiA.2 hA)
    (fun d _ oiB _ _ hB => hcB d oiB.1 oiB.2 hB)
    (fun d _ ib oiA oiB _ _ h2 hA hB hEvA hEvB hEvI => by
      rw [evalPureInterval_intersect (hbSafe ib (List.mem_of_getElem? h2)) hEvA hEvB] at hEvI; cases hEvI
      exact (optIntervalIntersect_contains_iff oiA oiB (c.getD d 0)).mpr ⟨hcA d oiA.1 oiA.2 hA, hcB d oiB.1 oiB.2 hB⟩)

/-! ### `dropSlicedCoords` ↔ `unslicedDim` and `computeInputBounds_sound` -/

private theorem unslicedDim_fold_shift : ∀ (slices : List (Option Expr)) (k d : Nat),
    (slices.zipIdx (k + 1)).foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) (d + 1) =
    (slices.zipIdx k).foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) d + 1
  | [], _, _ => rfl
  | s :: rest, k, d => by
    simp only [List.zipIdx_cons, List.foldl_cons]
    have hEq : (k + 1 ≤ d + 1 && s.isSome) = (k ≤ d && s.isSome) := by cases s <;> simp
    rw [hEq]; split <;> exact unslicedDim_fold_shift rest (k + 1) _

private theorem unslicedDim_cons_none (rest : List (Option Expr)) :
    ∀ d, unslicedDim (none :: rest) d = match d with | 0 => 0 | d' + 1 => unslicedDim rest d' + 1
  | 0 => foldl_inv (· = 0) _ (rest.zipIdx 1) 0 rfl fun od ⟨_, k⟩ h0 hmem => by
      obtain ⟨i, _, hget⟩ := List.getElem_of_mem hmem; rw [List.getElem_zipIdx] at hget; cases hget
      subst h0; simp [show ¬ (1 + i ≤ 0) by omega]
  | d' + 1 => by simpa [unslicedDim] using unslicedDim_fold_shift rest 0 d'

private theorem unslicedDim_cons_some (e : Expr) (rest : List (Option Expr)) (d : Nat) :
    unslicedDim (some e :: rest) d = unslicedDim rest d + 1 := by
  simpa [unslicedDim] using unslicedDim_fold_shift rest 0 d

private theorem dropSlicedCoords_cons (s? : Option Expr) (rest : List (Option Expr)) (x : Int) (xs : Coord) :
    dropSlicedCoords (s? :: rest) (x :: xs) =
      match s? with | some _ => dropSlicedCoords rest xs | none => x :: dropSlicedCoords rest xs := by
  have hShift : ∀ (ys : Coord) k,
      (ys.zipIdx (k + 1)).filterMap (fun p => match (s? :: rest)[p.2]? with | some (some _) => none | _ => some p.1) =
      (ys.zipIdx k).filterMap (fun p => match rest[p.2]? with | some (some _) => none | _ => some p.1) := by
    intro ys k; induction ys generalizing k with
    | nil => rfl
    | cons _ _ ih =>
      simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]
      cases rest[k]? with | none => simp [ih (k + 1)] | some o => cases o <;> simp [ih (k + 1)]
  unfold dropSlicedCoords; simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero]
  cases s? with | none => exact congrArg (x :: ·) (hShift xs 0) | some _ => exact hShift xs 0

/-- Indexing into `dropSlicedCoords slices c` at `d` equals indexing into `c` at `unslicedDim slices d`. -/
theorem dropSlicedCoords_getD_eq_unslicedDim (slices : List (Option Expr)) :
    ∀ (c : Coord) (d : Nat),
      (dropSlicedCoords slices c).getD d 0 = c.getD (unslicedDim slices d) 0 := by
  intro c d; match slices, c, d with
  | [], _, _ => simp [dropSlicedCoords, unslicedDim]
  | _ :: _, [], _ => simp [dropSlicedCoords]
  | some _ :: rest, _ :: xs, d =>
    rw [dropSlicedCoords_cons, unslicedDim_cons_some]; simpa using dropSlicedCoords_getD_eq_unslicedDim rest xs d
  | none :: rest, _ :: xs, 0 => simp [dropSlicedCoords_cons, unslicedDim_cons_none]
  | none :: rest, _ :: xs, d' + 1 =>
    rw [dropSlicedCoords_cons, unslicedDim_cons_none]
    simpa [List.getD_cons_succ] using dropSlicedCoords_getD_eq_unslicedDim rest xs d'

private theorem bindOutputCoords_fold_not_mem (c : Coord) {v : Var} :
    ∀ (ds : List Var) (k : Nat) (e : Env),
      v ∉ ds → (ds.zipIdx k).foldl (fun env (u, idx) => env.set u (.int (c.getD idx 0))) e v = e v
  | [], _, _, _ => rfl
  | u :: us, k, e, hnm => by
    simp only [List.mem_cons, not_or] at hnm; simp only [List.zipIdx_cons, List.foldl_cons]
    rw [bindOutputCoords_fold_not_mem c us (k + 1) _ hnm.2, Env.set_ne _ _ hnm.1]

private theorem bindOutputCoords_fold_mem (c : Coord) :
    ∀ (ds : List Var) (k : Nat) (e : Env), ds.Nodup → ∀ (i : Nat) (w : Var), ds[i]? = some w →
      (ds.zipIdx k).foldl (fun env (u, idx) => env.set u (.int (c.getD idx 0))) e w = some (.int (c.getD (k + i) 0))
  | [], _, _, _, _, _, h => by simp at h
  | u :: us, k, e, hnd, 0, w, hi => by
    simp only [List.nodup_cons] at hnd; simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
    simp only [List.zipIdx_cons, List.foldl_cons, Nat.add_zero]
    rw [bindOutputCoords_fold_not_mem c us (k + 1) _ hnd.1, Env.set_same]
  | u :: us, k, e, hnd, i' + 1, w, hi => by
    simp only [List.nodup_cons] at hnd; simp only [List.zipIdx_cons, List.foldl_cons]
    simpa [Nat.add_assoc, Nat.add_comm 1 i'] using bindOutputCoords_fold_mem c us (k + 1) _ hnd.2 i' w hi

theorem bindOutputCoords_lookup_mem (ρ : Env) {dims : List Var} (hnodup : dims.Nodup)
    (c : Coord) {d : Nat} {v : Var} (hd : dims[d]? = some v) :
    bindOutputCoords ρ dims c v = some (.int (c.getD d 0)) := by
  simpa [bindOutputCoords] using bindOutputCoords_fold_mem c dims 0 ρ hnodup d v hd

theorem bindOutputCoords_lookup_not_mem (ρ : Env) (dims : List Var) (c : Coord)
    {v : Var} (hnot : v ∉ dims) :
    bindOutputCoords ρ dims c v = ρ v :=
  bindOutputCoords_fold_not_mem c dims 0 ρ hnot

section UpdateDimEnvHelpers
variable {fnEnv : PureExprEnv} {ρ : Env} {env : List (Var × IntervalExpr)} {dv : Var} {iv : IntervalExpr} {lo hi : Int}
  (hnd : (env.map Prod.fst).Nodup) (hsf : ∀ q ∈ env, IntervalSafe (fun _ => True) q.2)
  (hev : ∀ q ∈ env, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h))
  (hsfIv : IntervalSafe (fun _ => True) iv) (hevIv : evalPureInterval fnEnv ρ iv = .ok (some lo, some hi))
include hnd hsf hev hsfIv hevIv

private theorem updateDimEnv_eval_bounded :
    ∀ q ∈ updateDimEnv env dv iv, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h) := by
  intro q hq; have hlk := (mem_dimEnv_iff_lookup (updateDimEnv_nodup hnd dv iv)).mp hq
  by_cases hqdv : q.1 = dv
  · rw [hqdv, dimEnvLookup_updateDimEnv_same hnd dv iv] at hlk
    cases hprev : dimEnvLookup env dv with
    | none => simp only [hprev, Option.some.injEq] at hlk; exact ⟨lo, hi, hlk ▸ hevIv⟩
    | some prev =>
      simp only [hprev, Option.some.injEq] at hlk; have hmemP := (mem_dimEnv_iff_lookup hnd).mpr hprev
      obtain ⟨lP, hP, hevP⟩ := hev (dv, prev) hmemP
      have hU := evalPureInterval_emptyAwareIntervalUnion (hsf _ hmemP) hsfIv hevP hevIv
      have ⟨l, h, hEq⟩ : ∃ l h, optIntervalEmptyAwareUnion (some lP, some hP) (some lo, some hi) = (some l, some h) := by
        unfold optIntervalEmptyAwareUnion; dsimp only; split <;> (try split) <;> exact ⟨_, _, rfl⟩
      exact ⟨l, h, by rw [← hlk, hU, hEq]⟩
  · rw [dimEnvLookup_updateDimEnv_ne hqdv iv] at hlk; exact hev q ((mem_dimEnv_iff_lookup hnd).mpr hlk)

private theorem updateDimEnv_contains {v : Var} {x : Int}
    (h : (∃ iv0, dimEnvLookup env v = some iv0 ∧ ∀ oi, evalPureInterval fnEnv ρ iv0 = .ok oi → OptIntervalContains oi x) ∨
         (v = dv ∧ OptIntervalContains (some lo, some hi) x)) :
    ∃ iv1, dimEnvLookup (updateDimEnv env dv iv) v = some iv1 ∧
      ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi → OptIntervalContains oi x := by
  by_cases hvd : v = dv
  · subst hvd; rw [dimEnvLookup_updateDimEnv_same hnd v iv]
    cases hprev : dimEnvLookup env v with
    | none =>
      rcases h with ⟨_, hlk, _⟩ | ⟨_, hc⟩
      · simp [hprev] at hlk
      · exact ⟨iv, rfl, fun oi hoi => by rw [hevIv] at hoi; cases hoi; exact hc⟩
    | some prev =>
      refine ⟨emptyAwareIntervalUnion prev iv, rfl, fun oi hoi => ?_⟩
      have hmemP := (mem_dimEnv_iff_lookup hnd).mpr hprev; obtain ⟨_, _, hevP⟩ := hev (v, prev) hmemP
      rw [evalPureInterval_emptyAwareIntervalUnion (hsf _ hmemP) hsfIv hevP hevIv] at hoi; cases hoi
      rcases h with ⟨_, hlk, hc0⟩ | ⟨_, hc⟩
      · rw [hprev] at hlk; cases hlk; exact optIntervalEmptyAwareUnion_contains_left (hc0 _ hevP)
      · exact optIntervalEmptyAwareUnion_contains_right hc
  · rcases h with ⟨iv0, hlk, hc0⟩ | ⟨rfl, _⟩
    · rw [dimEnvLookup_updateDimEnv_ne hvd iv]; exact ⟨iv0, hlk, hc0⟩
    · exact absurd rfl hvd

end UpdateDimEnvHelpers

/-- **Top-Level Soundness of `computeInputBounds`**:
    For any output `o = f.outputs[j]` and any coordinate `c` in `evalOutBoxes[j]`,
    every input coordinate `cIn` required by `inp.bounds` (at `c`) and `inp.inputCrop`
    lies inside `evalPureBox fnEnv ρ (computeInputBounds f inp outBoxes)`. -/
theorem computeInputBounds_sound {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {inp : FuncInput} {outBoxes : List BoxExpr}
    {evalOutBoxes : List (List (Option Int × Option Int))}
    (hLen : outBoxes.length = f.outputs.length)
    (hEvalLen : evalOutBoxes.length = outBoxes.length)
    (hBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesEval : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxes[k]? = some ob → evalOutBoxes[k]? = some eob →
      evalPureBox fnEnv ρ ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi))
    (hBoundsSafe : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hCropSafe : BoxSafe (fun _ => True) inp.inputCrop)
    {j : Nat} {o : FuncOutput} {eob : List (Option Int × Option Int)}
    (ho : f.outputs[j]? = some o)
    (heob : evalOutBoxes[j]? = some eob)
    (hDimsUnique : o.dims.Nodup)
    (hAllDimVarsInO : ∀ o' ∈ f.outputs, ∀ v ∈ o'.dims, v ∈ o.dims)
    (hDimsInRange : ∀ d < o.dims.length, unslicedDim inp.outputSlice d < eob.length)
    {c : Coord}
    (hc : MathBuf.CoordInOptBox eob c)
    {reqBox cropBox compBox : List (Option Int × Option Int)}
    (hReq : evalPureBox fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) inp.bounds = .ok reqBox)
    (hCrop : evalPureBox fnEnv ρ inp.inputCrop = .ok cropBox)
    (hComp : evalPureBox fnEnv ρ (computeInputBounds f inp outBoxes) = .ok compBox)
    {cIn : Coord}
    (hcReq : MathBuf.CoordInOptBox reqBox cIn)
    (hcCrop : MathBuf.CoordInOptBox cropBox cIn) :
    MathBuf.CoordInOptBox compBox cIn := by
  let dimEnv := collectSymOutputDimEnv f inp.outputSlice outBoxes
  let ρ' := bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)
  have hPairInfo {o' ob'} (hp : (o', ob') ∈ f.outputs.zip outBoxes) :
      BoxSafe (fun _ => True) ob' ∧ (∀ v ∈ o'.dims, v ∈ o.dims) ∧
      ∀ iv ∈ ob', ∃ l h, evalPureInterval fnEnv ρ iv = .ok (some l, some h) := by
    obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hp
    have ⟨hk1, hk2⟩ : k < f.outputs.length ∧ k < outBoxes.length := by simp at hk; omega
    rw [List.getElem_zip] at hget; cases hget
    obtain ⟨hev, hbnd⟩ := hBoxesEval k _ _ (List.getElem?_eq_getElem hk2) (List.getElem?_eq_getElem (by omega))
    obtain ⟨_, hMap⟩ := evalPureBox_getElem?_ok hev
    refine ⟨hBoxesSafe _ (List.getElem_mem hk2), hAllDimVarsInO _ (List.getElem_mem hk1), fun iv hiv => ?_⟩
    obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hiv; obtain ⟨oi, hoi, hevIv⟩ := hMap d _ (List.getElem?_eq_getElem hd)
    obtain ⟨l, h, rfl⟩ := hbnd oi (List.mem_of_getElem? hoi); exact ⟨l, h, hevIv⟩
  let Inv (e : List (Var × IntervalExpr)) : Prop :=
    (e.map Prod.fst).Nodup ∧ (∀ q ∈ e, IntervalSafe (fun _ => True) q.2) ∧
    (∀ q ∈ e, q.1 ∈ o.dims) ∧ (∀ q ∈ e, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h))
  have hInvNil : Inv [] := ⟨List.nodup_nil, by simp, by simp, by simp⟩
  have hInvStep env o' ob' dv d iv (hI : Inv env) (hP : (o', ob') ∈ f.outputs.zip outBoxes)
      (hD : (dv, d) ∈ o'.dims.zipIdx) (hg : ob'[unslicedDim inp.outputSlice d]? = some iv) : Inv (updateDimEnv env dv iv) := by
    obtain ⟨hnd, hsf, hkeys, hev⟩ := hI; obtain ⟨hpb, hpkeys, hpev⟩ := hPairInfo hP
    have hsIv := hpb iv (List.mem_of_getElem? hg); obtain ⟨lo, hi, hevIv⟩ := hpev iv (List.mem_of_getElem? hg)
    refine ⟨updateDimEnv_nodup hnd dv iv, updateDimEnv_safe hsf hsIv, fun q hq => ?_,
      updateDimEnv_eval_bounded hnd hsf hev hsIv hevIv⟩
    have hlk := (mem_dimEnv_iff_lookup (updateDimEnv_nodup hnd dv iv)).mp hq
    by_cases hqd : q.1 = dv
    · exact hqd ▸ hpkeys dv (mem_of_mem_zipIdx hD)
    · rw [dimEnvLookup_updateDimEnv_ne hqd iv] at hlk; exact hkeys q ((mem_dimEnv_iff_lookup hnd).mpr hlk)
  have hInvDim : Inv dimEnv := collectSymOutputDimEnv_inv Inv f inp.outputSlice outBoxes hInvNil hInvStep
  have hjLt : j < outBoxes.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
  set obJ := outBoxes[j]; have hobJ : outBoxes[j]? = some obJ := List.getElem?_eq_getElem hjLt
  obtain ⟨hevObJ, hBndObJ⟩ := hBoxesEval j obJ eob hobJ heob; obtain ⟨hLenObJ, hMapObJ⟩ := evalPureBox_getElem?_ok hevObJ
  have hPairJ : (o, obJ) ∈ f.outputs.zip outBoxes := List.mem_iff_getElem.mpr ⟨j, by simp [hLen]; omega, by
    rw [List.getElem_zip]; exact Prod.ext (Option.some.inj (by rw [← List.getElem?_eq_getElem (by omega), ho])) rfl⟩
  have hHasBound (d : Nat) (v : Var) (hd : o.dims[d]? = some v) :
      ∃ iv1, dimEnvLookup dimEnv v = some iv1 ∧
        ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi → OptIntervalContains oi (c.getD (unslicedDim inp.outputSlice d) 0) := by
    have hodLt : unslicedDim inp.outputSlice d < obJ.length := by have := hDimsInRange d (List.getElem?_eq_some_iff.mp hd).1; omega
    have hObGet : obJ[unslicedDim inp.outputSlice d]? = some obJ[unslicedDim inp.outputSlice d] := List.getElem?_eq_getElem hodLt
    obtain ⟨oiD, hoiD, hevIvD⟩ := hMapObJ _ _ hObGet; obtain ⟨loD, hiD, rfl⟩ := hBndObJ oiD (List.mem_of_getElem? hoiD)
    refine collectSymOutputDimEnv_establishes Inv
      (fun e => ∃ iv1, dimEnvLookup e v = some iv1 ∧ ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi →
        OptIntervalContains oi (c.getD (unslicedDim inp.outputSlice d) 0))
      f inp.outputSlice outBoxes o obJ v d _ hPairJ (List.mem_iff_getElem?.mpr ⟨d, by simp [List.getElem?_zipIdx, hd]⟩)
      hObGet hInvNil hInvStep
      (fun e hI => updateDimEnv_contains hI.1 hI.2.1 hI.2.2.2
        (hBoxesSafe obJ (List.mem_of_getElem? hobJ) _ (List.mem_of_getElem? hObGet)) hevIvD (Or.inr ⟨rfl, hc _ (some loD) (some hiD) hoiD⟩))
      (fun e o' ob' dv d' iv hI hQ hP _ hg => by
        obtain ⟨hpb, _, hpev⟩ := hPairInfo hP; obtain ⟨_, _, hevIv⟩ := hpev iv (List.mem_of_getElem? hg)
        exact updateDimEnv_contains hI.1 hI.2.1 hI.2.2.2 (hpb iv (List.mem_of_getElem? hg)) hevIv (Or.inl hQ))
  have hDimAllBound p (hp : p ∈ dimEnv) :
      ∃ lo hi xv, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧ ρ' p.1 = some (.int xv) ∧ lo ≤ xv ∧ xv ≤ hi := by
    obtain ⟨d, hd, hgetD⟩ := List.getElem_of_mem (hInvDim.2.2.1 p hp)
    have hgetD' : o.dims[d]? = some p.1 := hgetD ▸ List.getElem?_eq_getElem hd
    obtain ⟨lo, hi, hevP⟩ := hInvDim.2.2.2 p hp; obtain ⟨iv1, hlk1, hc1⟩ := hHasBound d p.1 hgetD'
    have hlkP := (mem_dimEnv_iff_lookup hInvDim.1).mp hp; rw [hlk1] at hlkP; cases hlkP; have hCont := hc1 _ hevP
    refine ⟨lo, hi, _, hevP, ?_, hCont.1 lo rfl, hCont.2 hi rfl⟩
    dsimp only [ρ']; rw [bindOutputCoords_lookup_mem ρ hDimsUnique _ hgetD', dropSlicedCoords_getD_eq_unslicedDim]
  have hAgree v (hNone : dimEnvLookup dimEnv v = none) : ρ' v = ρ v := by
    apply bindOutputCoords_lookup_not_mem; intro hvInO; obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hvInO
    obtain ⟨_, hlk, _⟩ := hHasBound d _ (List.getElem?_eq_getElem hd); simp [hNone] at hlk
  obtain ⟨_, hReqMap⟩ := evalPureBox_getElem?_ok hReq; obtain ⟨_, hCropMap⟩ := evalPureBox_getElem?_ok hCrop
  obtain ⟨hLenComp, hCompMap⟩ := evalPureBox_eq_ok_iff.mp hComp; intro d lo? hi? hd
  have hdInB : d < inp.bounds.length := by have := (List.getElem?_eq_some_iff.mp hd).1; simp [computeInputBounds] at hLenComp; omega
  have hib : inp.bounds[d]? = some inp.bounds[d] := List.getElem?_eq_getElem hdInB
  obtain ⟨reqIv, hreqIvGet, hreqIvEval⟩ := hReqMap d inp.bounds[d] hib
  have ⟨cropIv, hCropEval, hxCrop⟩ : ∃ cropIv,
      (match inp.inputCrop[d]? with
       | some ic => if ic.min.isSome || ic.max.isSome then evalPureInterval fnEnv ρ ic = .ok cropIv else cropIv = (none, none)
       | none => cropIv = (none, none)) ∧ OptIntervalContains cropIv (cIn.getD d 0) := by
    cases hic : inp.inputCrop[d]? with
    | none => exact ⟨(none, none), rfl, by simp [OptIntervalContains]⟩
    | some ic =>
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · obtain ⟨ci, hciGet, hciEv⟩ := hCropMap d ic hic; exact ⟨ci, by simp [hnt, hciEv], hcCrop d ci.1 ci.2 hciGet⟩
      · exact ⟨(none, none), by simp [hnt], by simp [OptIntervalContains]⟩
  have hGetComp : (computeInputBounds f inp outBoxes)[d]? = some (boundsOfIntervalWithCrop dimEnv inp.bounds[d] inp.inputCrop[d]?) := by
    simp only [computeInputBounds, List.getElem?_map, List.getElem?_zipIdx, hib, Option.map_some, Nat.zero_add]; rfl
  exact boundsOfIntervalWithCrop_sound hInvDim.1 hInvDim.2.1 hDimAllBound hAgree
    (hBoundsSafe _ (List.mem_of_getElem? hib)) hreqIvEval hCropEval (fun ic hic => hCropSafe ic (List.mem_of_getElem? hic))
    (hcReq d reqIv.1 reqIv.2 hreqIvGet) hxCrop (hCompMap d _ (lo?, hi?) hGetComp hd)

theorem computeInputBounds_safe {okVar : Var → Prop}
    {f : Func} {inp : FuncInput} {outBoxes : List BoxExpr}
    (hBoxes : ∀ ob ∈ outBoxes, BoxSafe okVar ob)
    (hBounds : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true →
          (dimEnvLookup (collectSymOutputDimEnv f inp.outputSlice outBoxes) v).isSome = false → okVar v) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true →
          (dimEnvLookup (collectSymOutputDimEnv f inp.outputSlice outBoxes) v).isSome = false → okVar v))
    (hCrop : BoxSafe okVar inp.inputCrop) :
    BoxSafe okVar (computeInputBounds f inp outBoxes) := by
  intro iv hiv; simp only [computeInputBounds, List.mem_map] at hiv
  rcases hiv with ⟨⟨ib, d⟩, hmem, rfl⟩
  exact boundsOfIntervalWithCrop_safe (collectSymOutputDimEnv_safe hBoxes)
    (collectSymOutputDimEnv_nodup f inp.outputSlice outBoxes)
    (hBounds ib (mem_of_mem_zipIdx hmem)) (fun ic hic => hCrop ic (List.mem_of_getElem? hic))

end Slinky.Builder
