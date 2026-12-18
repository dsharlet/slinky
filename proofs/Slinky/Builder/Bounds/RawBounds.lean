/-
Soundness, monotonicity, and sanitization preservation of rawBoundsOfExpr.
-/

module

public import Slinky.Builder.Bounds.Defs

@[expose] public section

namespace Slinky.Builder

/-! ### Shared Optional-Endpoint & IntervalExpr Helpers -/

private theorem intervalExpr_union_eq (a b : IntervalExpr) :
    IntervalExpr.union a b =
      ⟨a.min.bind (fun x => b.min.map (.binOp .min x ·)), a.max.bind (fun x => b.max.map (.binOp .max x ·))⟩ := by
  rcases a with ⟨la, ha⟩; rcases b with ⟨lb, hb⟩; cases la <;> cases lb <;> cases ha <;> cases hb <;> rfl

private theorem optIntervalUnion_eq (a b : Option Int × Option Int) :
    optIntervalUnion a b = (a.1.bind (fun x => b.1.map (min x ·)), a.2.bind (fun x => b.2.map (max x ·))) := by
  rcases a with ⟨la, ha⟩; rcases b with ⟨lb, hb⟩; cases la <;> cases lb <;> cases ha <;> cases hb <;> rfl

private theorem isSome_bind_map {α β γ : Type} (a : Option α) (b : Option β) (f : α → β → γ) :
    (a.bind fun x => b.map (f x ·)).isSome = (a.isSome && b.isSome) := by cases a <;> cases b <;> rfl

private theorem rawBoundsOfExpr_of_not_uses (dimBounds : Var → Option IntervalExpr) (e : Expr)
    (h : exprUsesVarPred (fun v => (dimBounds v).isSome) e = false) :
    rawBoundsOfExpr dimBounds e = ⟨some e, some e⟩ := by unfold rawBoundsOfExpr; simp [h]

private theorem evalExprBounds_of_not_uses (fnEnv : PureExprEnv) (ρ : Env) (dimBounds : Var → Option Interval) (e : Expr)
    (h : exprUsesVarPred (fun v => (dimBounds v).isSome) e = false) :
    evalExprBounds fnEnv ρ dimBounds e = (do let v ← evalPureInt fnEnv ρ e; .ok (some v, some v)) := by
  unfold evalExprBounds; simp [h]

/-! ### Soundness of `rawBoundsOfExpr` -/

private abbrev EndpointBounds (fnEnv : PureExprEnv) (ρ : Env) (iv : IntervalExpr) (x : Int) : Prop :=
  (∀ loE lo, iv.min = some loE → evalPureInt fnEnv ρ loE = .ok lo → lo ≤ x) ∧
  (∀ hiE hi, iv.max = some hiE → evalPureInt fnEnv ρ hiE = .ok hi → x ≤ hi)

section SoundHelpers
variable {fnEnv : PureExprEnv} {ρ : Env}

private theorem endpointBounds_all {x : Int} : EndpointBounds fnEnv ρ IntervalExpr.all x :=
  ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩

private theorem endpointBounds_point {e : Expr} {x : Int} (h : evalPureInt fnEnv ρ e = .ok x) :
    EndpointBounds fnEnv ρ ⟨some e, some e⟩ x :=
  ⟨fun _ _ hm he => by peel_monad at hm; subst hm; rw [h] at he; peel_monad at he; omega,
   fun _ _ hm he => by peel_monad at hm; subst hm; rw [h] at he; peel_monad at he; omega⟩

private theorem rawBoundsOfExpr_sound_noDim {ρ' : Env} {dimBounds : Var → Option IntervalExpr}
    (hAgree : ∀ v, dimBounds v = none → ρ' v = ρ v) {e : Expr} {x : Int} (hnb : exprHasNoBufField e = true)
    (hx : evalPureInt fnEnv ρ' e = .ok x) (hNot : ¬ exprUsesVarPred (fun v => (dimBounds v).isSome) e = true) :
    EndpointBounds fnEnv ρ ⟨some e, some e⟩ x := by
  have hEq : evalPureInt fnEnv ρ' e = evalPureInt fnEnv ρ e := by
    apply evalPureInt_agreeOn; intro v hv; apply hAgree v
    cases hdb : dimBounds v with
    | none => rfl
    | some _ => exact absurd (exprMentionsVar_imp_usesVarPred (by simp [hdb]) e hnb hv) hNot
  exact endpointBounds_point (hEq ▸ hx)

private theorem sound_optBinOp {op : BinOp} {ea? eb? : Option Expr} {P : Int → Prop}
    (hop : op = .add ∨ op = .sub ∨ op = .mul ∨ op = .div ∨ op = .mod ∨ op = .min ∨ op = .max)
    (hpb : ∀ e, eb? = some e → isPureExpr e = true)
    (h : ∀ ea eb na nb, ea? = some ea → eb? = some eb →
      evalPureInt fnEnv ρ ea = .ok na → evalPureInt fnEnv ρ eb = .ok nb → P (evalIntBinOp op na nb)) :
    ∀ e n, ea?.bind (fun x => eb?.map (.binOp op x ·)) = some e → evalPureInt fnEnv ρ e = .ok n → P n := by
  intro e n hev hn; peel_monad at hev; rcases hev with ⟨ea, hea, eb, heb, rfl⟩
  obtain ⟨na, nb, hna, hnb, rfl⟩ := evalPureInt_binOp_inv hop (hpb eb heb) hn
  exact h ea eb na nb hea heb hna hnb

private theorem binOp_sound_helper {op : BinOp} {ia ib : IntervalExpr} {va vb : Int}
    (hop : op = .add ∨ op = .sub ∨ op = .mul ∨ op = .div ∨ op = .mod ∨ op = .min ∨ op = .max)
    (hMono : ∀ a₁ a₂ b₁ b₂, a₁ ≤ a₂ → b₁ ≤ b₂ → evalIntBinOp op a₁ b₁ ≤ evalIntBinOp op a₂ b₂)
    (hbSafe : IntervalSafe (fun _ => True) ib) (ha : EndpointBounds fnEnv ρ ia va) (hb : EndpointBounds fnEnv ρ ib vb) :
    EndpointBounds fnEnv ρ ⟨ia.min.bind (fun x => ib.min.map (.binOp op x ·)), ia.max.bind (fun x => ib.max.map (.binOp op x ·))⟩
      (evalIntBinOp op va vb) :=
  ⟨sound_optBinOp hop (fun _ he => (hbSafe.1 _ he).1) fun _ _ _ _ h1 h2 hna hnb => hMono _ _ _ _ (ha.1 _ _ h1 hna) (hb.1 _ _ h2 hnb),
   sound_optBinOp hop (fun _ he => (hbSafe.2 _ he).1) fun _ _ _ _ h1 h2 hna hnb => hMono _ _ _ _ (ha.2 _ _ h1 hna) (hb.2 _ _ h2 hnb)⟩

private theorem evalPureInt_fourCorners_inv {op : BinOp} (hop : op = .min ∨ op = .max)
    {a₁ a₂ b₁ b₂ : Expr} {n : Int} (pa1 : isPureExpr a₁ = true) (pa2 : isPureExpr a₂ = true)
    (pb1 : isPureExpr b₁ = true) (pb2 : isPureExpr b₂ = true)
    (h : evalPureInt fnEnv ρ (.binOp op (.binOp op (.binOp .mul a₁ b₁) (.binOp .mul a₁ b₂))
      (.binOp op (.binOp .mul a₂ b₁) (.binOp .mul a₂ b₂))) = .ok n) :
    ∃ na1 na2 nb1 nb2, evalPureInt fnEnv ρ a₁ = .ok na1 ∧ evalPureInt fnEnv ρ a₂ = .ok na2 ∧
      evalPureInt fnEnv ρ b₁ = .ok nb1 ∧ evalPureInt fnEnv ρ b₂ = .ok nb2 ∧
      n = evalIntBinOp op (evalIntBinOp op (na1 * nb1) (na1 * nb2)) (evalIntBinOp op (na2 * nb1) (na2 * nb2)) := by
  have hop7 : op = .add ∨ op = .sub ∨ op = .mul ∨ op = .div ∨ op = .mod ∨ op = .min ∨ op = .max := by rcases hop with rfl | rfl <;> simp
  obtain ⟨_, _, hm1, hm2, rfl⟩ := evalPureInt_binOp_inv hop7 (by simp [isPureExpr, pa2, pb1, pb2]) h
  obtain ⟨_, _, hp1, hp2, rfl⟩ := evalPureInt_binOp_inv hop7 (by simp [isPureExpr, pa1, pb2]) hm1
  obtain ⟨_, _, hp3, hp4, rfl⟩ := evalPureInt_binOp_inv hop7 (by simp [isPureExpr, pa2, pb2]) hm2
  obtain ⟨na1, nb1, hna1, hnb1, rfl⟩ := evalPureInt_binOp_inv (by simp) pb1 hp1
  obtain ⟨na1', nb2, hna1', hnb2, rfl⟩ := evalPureInt_binOp_inv (by simp) pb2 hp2
  obtain ⟨na2, nb1', hna2, hnb1', rfl⟩ := evalPureInt_binOp_inv (by simp) pb1 hp3
  obtain ⟨na2', nb2', hna2', hnb2', rfl⟩ := evalPureInt_binOp_inv (by simp) pb2 hp4
  rw [hna1] at hna1'; rw [hna2] at hna2'; rw [hnb1] at hnb1'; rw [hnb2] at hnb2'
  peel_monad at hna1' hna2' hnb1' hnb2'; subst hna1' hna2' hnb1' hnb2'
  exact ⟨na1, na2, nb1, nb2, hna1, hna2, hnb1, hnb2, rfl⟩

private theorem mul_sound_helper {ia ib : IntervalExpr} {va vb : Int}
    (haSafe : IntervalSafe (fun _ => True) ia) (hbSafe : IntervalSafe (fun _ => True) ib)
    (ha : EndpointBounds fnEnv ρ ia va) (hb : EndpointBounds fnEnv ρ ib vb) :
    EndpointBounds fnEnv ρ (match ia.min, ia.max, ib.min, ib.max with
      | some a₁, some a₂, some b₁, some b₂ =>
        ⟨some (Expr.min (Expr.min (Expr.mul a₁ b₁) (Expr.mul a₁ b₂)) (Expr.min (Expr.mul a₂ b₁) (Expr.mul a₂ b₂))),
         some (Expr.max (Expr.max (Expr.mul a₁ b₁) (Expr.mul a₁ b₂)) (Expr.max (Expr.mul a₂ b₁) (Expr.mul a₂ b₂)))⟩
      | _, _, _, _ => IntervalExpr.all) (va * vb) := by
  rcases ia with ⟨_ | a₁, _ | a₂⟩ <;> try exact endpointBounds_all
  rcases ib with ⟨_ | b₁, _ | b₂⟩ <;> try exact endpointBounds_all
  constructor <;> (
    intro _ _ hm he; peel_monad at hm; subst hm
    obtain ⟨na1, na2, nb1, nb2, h1, h2, h3, h4, rfl⟩ :=
      evalPureInt_fourCorners_inv (by simp) (haSafe.1 a₁ rfl).1 (haSafe.2 a₂ rfl).1 (hbSafe.1 b₁ rfl).1 (hbSafe.2 b₂ rfl).1 he
    have hc := mul_in_four_corners ⟨ha.1 _ _ rfl h1, ha.2 _ _ rfl h2⟩ ⟨hb.1 _ _ rfl h3, hb.2 _ _ rfl h4⟩)
  · exact hc.1
  · exact hc.2

private theorem div_sound_helper {ia : IntervalExpr} {va c : Int} (hc : c > 0) (ha : EndpointBounds fnEnv ρ ia va) :
    EndpointBounds fnEnv ρ ⟨ia.min.map (Expr.div · (.const c)), ia.max.map (Expr.div · (.const c))⟩ (slinkyDiv va c) := by
  constructor <;> (
    intro _ _ hm he; peel_monad at hm; rcases hm with ⟨e, heq, rfl⟩
    obtain ⟨na, nc, hna, hnc, rfl⟩ := evalPureInt_binOp_inv (by simp) rfl he
    rw [evalPureInt_const] at hnc; peel_monad at hnc; subst hnc)
  · exact slinkyDiv_mono (ha.1 _ _ heq hna) hc
  · exact slinkyDiv_mono (ha.2 _ _ heq hna) hc

private theorem union_sound_helper {it if_ : IntervalExpr} {x : Int}
    (hfSafe : IntervalSafe (fun _ => True) if_) (h : EndpointBounds fnEnv ρ it x ∨ EndpointBounds fnEnv ρ if_ x) :
    EndpointBounds fnEnv ρ (IntervalExpr.union it if_) x := by
  rw [intervalExpr_union_eq]
  exact ⟨sound_optBinOp (by simp) (fun _ he => (hfSafe.1 _ he).1) fun _ _ _ _ h1 h2 ht hf => by
           rcases h with h | h <;> [have := h.1 _ _ h1 ht; have := h.1 _ _ h2 hf] <;> (simp [evalIntBinOp]; omega),
         sound_optBinOp (by simp) (fun _ he => (hfSafe.2 _ he).1) fun _ _ _ _ h1 h2 ht hf => by
           rcases h with h | h <;> [have := h.2 _ _ h1 ht; have := h.2 _ _ h2 hf] <;> (simp [evalIntBinOp]; omega)⟩

end SoundHelpers

/-- **Soundness of `rawBoundsOfExpr`** (endpoint-wise). -/
theorem rawBoundsOfExpr_sound {fnEnv : PureExprEnv} {ρ ρ' : Env}
    {dimBounds : Var → Option IntervalExpr}
    (hDimSafe : ∀ v iv, dimBounds v = some iv → IntervalSafe (fun _ => True) iv)
    (hDimBound : ∀ v iv, dimBounds v = some iv →
      ∃ oi xv, evalPureInterval fnEnv ρ iv = .ok oi ∧ ρ' v = some (.int xv) ∧
        OptIntervalContains oi xv)
    (hAgree : ∀ v, dimBounds v = none → ρ' v = ρ v) :
    ∀ (e : Expr) {x : Int},
      isPureExpr e = true →
      exprHasNoBufField e = true →
      evalPureInt fnEnv ρ' e = .ok x →
      (∀ loE lo, (rawBoundsOfExpr dimBounds e).min = some loE →
        evalPureInt fnEnv ρ loE = .ok lo → lo ≤ x) ∧
      (∀ hiE hi, (rawBoundsOfExpr dimBounds e).max = some hiE →
        evalPureInt fnEnv ρ hiE = .ok hi → x ≤ hi)
  | e, x, hp, hnb, hx => by
    by_cases hUse : exprUsesVarPred (fun v => (dimBounds v).isSome) e = false
    · rw [rawBoundsOfExpr_of_not_uses _ _ hUse]; exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hUse])
    · simp only [Bool.not_eq_false] at hUse
      cases e
      all_goals try (simp [exprUsesVarPred] at hUse; done)
      all_goals (unfold rawBoundsOfExpr; simp only [hUse, Bool.not_true, Bool.false_eq_true, ↓reduceIte])
      all_goals try exact endpointBounds_all
      case var sym =>
        cases hdb : dimBounds sym with
        | none =>
          have hEq : evalPureInt fnEnv ρ' (.var sym) = evalPureInt fnEnv ρ (.var sym) := by
            apply evalPureInt_agreeOn; intro v hv; simp only [exprMentionsVar, beq_iff_eq] at hv; subst hv; exact hAgree v hdb
          exact endpointBounds_point (hEq ▸ hx)
        | some iv =>
          obtain ⟨⟨oi1, oi2⟩, xv, hoi, hρ', hcont⟩ := hDimBound sym iv hdb
          have hxv : x = xv := by simp [evalPureInt, evalPureExpr, evalExpr, hρ', Except.map, bind, Except.bind] at hx; exact hx.symm
          subst hxv; have ⟨h1, h2⟩ := (evalPureInterval_iff ..).mp hoi
          exact ⟨fun _ _ hm he => by
                   rw [hm] at h1; cases oi1 with | none => exact absurd h1 id | some n =>
                   dsimp [OptEndpointEval] at h1; rw [he] at h1; peel_monad at h1; exact h1 ▸ hcont.1 n rfl,
                 fun _ _ hm he => by
                   rw [hm] at h2; cases oi2 with | none => exact absurd h2 id | some n =>
                   dsimp [OptEndpointEval] at h2; rw [he] at h2; peel_monad at h2; exact h2 ▸ hcont.2 n rfl⟩
      case binOp op a b =>
        simp only [isPureExpr, exprHasNoBufField, Bool.and_eq_true] at hp hnb
        have haSafe := rawBoundsOfExpr_safe hDimSafe a hp.1 hnb.1 (fun _ _ _ => trivial)
        have hbSafe := rawBoundsOfExpr_safe hDimSafe b hp.2 hnb.2 (fun _ _ _ => trivial)
        cases op with
        | add | min | max =>
          obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hx
          exact binOp_sound_helper (by simp) (by intros; simp [evalIntBinOp]; omega) hbSafe
            (rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva)
            (rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb)
        | sub =>
          obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hx
          have ha := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva
          have hb := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb
          exact ⟨sound_optBinOp (by simp) (fun _ he => (hbSafe.2 _ he).1) fun _ _ _ _ h1 h2 hna hnb => by
                   have := ha.1 _ _ h1 hna; have := hb.2 _ _ h2 hnb; simp [evalIntBinOp]; omega,
                 sound_optBinOp (by simp) (fun _ he => (hbSafe.1 _ he).1) fun _ _ _ _ h1 h2 hna hnb => by
                   have := ha.2 _ _ h1 hna; have := hb.1 _ _ h2 hnb; simp [evalIntBinOp]; omega⟩
        | mul =>
          obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hx
          exact mul_sound_helper haSafe hbSafe (rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva)
            (rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb)
        | div =>
          cases b with
          | const c =>
            by_cases hc : c > 0 <;> simp only [hc, ↓reduceIte]
            · obtain ⟨va, _, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hx
              rw [evalPureInt_const] at hvb; peel_monad at hvb; subst hvb
              exact div_sound_helper hc (rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva)
            · exact endpointBounds_all
          | _ => exact endpointBounds_all
        | mod =>
          cases b with
          | const c =>
            by_cases hc : c > 0 <;> simp only [hc, ↓reduceIte]
            · obtain ⟨va, _, _, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hx
              rw [evalPureInt_const] at hvb; peel_monad at hvb; subst hvb
              have := slinkyMod_nonneg va (by omega : c ≠ 0); have := slinkyMod_lt va hc
              exact ⟨fun _ _ h he => by peel_monad at h; subst h; rw [evalPureInt_const] at he; peel_monad at he; simp [evalIntBinOp]; omega,
                     fun _ _ h he => by peel_monad at h; subst h; rw [evalPureInt_const] at he; peel_monad at he; simp [evalIntBinOp]; omega⟩
            · exact endpointBounds_all
          | _ => exact endpointBounds_all
        | eq | ne | lt | le | and | or => exact endpointBounds_all
      case select c t f =>
        simp only [isPureExpr, exprHasNoBufField, Bool.and_eq_true] at hp hnb
        exact union_sound_helper (rawBoundsOfExpr_safe hDimSafe f hp.2 hnb.2 (fun _ _ _ => trivial)) <|
          (evalPureInt_select_inv hp.1.2 hp.2 hx).imp
            (rawBoundsOfExpr_sound hDimSafe hDimBound hAgree t hp.1.2 hnb.1.2)
            (rawBoundsOfExpr_sound hDimSafe hDimBound hAgree f hp.2 hnb.2)
      case intrinsic fn args =>
        cases fn with
        | abs =>
          cases args with | nil => exact endpointBounds_all | cons a? rest =>
          cases a? with | none => exact endpointBounds_all | some a =>
          cases rest with | cons _ _ => exact endpointBounds_all | nil =>
          dsimp only
          simp only [isPureExpr, isPureIntrinsic, isPureExprOptList, exprHasNoBufField,
            exprHasNoBufFieldOptList, Bool.true_and, Bool.and_true] at hp hnb
          obtain ⟨va, hva, rfl⟩ := evalPureInt_abs_inv hx
          have haSafe := rawBoundsOfExpr_safe hDimSafe a hp hnb (fun _ _ _ => trivial)
          have ha := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp hnb hva
          have hAbs : (0 : Int) ≤ Int.ofNat va.natAbs ∧ (Int.ofNat va.natAbs = va ∨ Int.ofNat va.natAbs = -va) :=
            ⟨Int.natCast_nonneg _, by cases va <;> simp⟩
          have hLo0 : ∀ loE lo, some (.const 0) = some loE → evalPureInt fnEnv ρ loE = .ok lo → lo ≤ Int.ofNat va.natAbs :=
            fun _ _ h he => by peel_monad at h; subst h; rw [evalPureInt_const] at he; peel_monad at he; omega
          cases h1 : (rawBoundsOfExpr dimBounds a).min with | none => exact ⟨hLo0, by simp⟩ | some loA =>
          cases h2 : (rawBoundsOfExpr dimBounds a).max with | none => exact ⟨hLo0, by simp⟩ | some hiA =>
          refine ⟨hLo0, fun _ _ hmax hhi => ?_⟩; peel_monad at hmax; subst hmax
          obtain ⟨_, nHi, hNeg, hHi', rfl⟩ := evalPureInt_binOp_inv (by simp) (haSafe.2 hiA h2).1 hhi
          obtain ⟨_, nLo, h0, hLo', rfl⟩ := evalPureInt_binOp_inv (by simp) (haSafe.1 loA h1).1 hNeg
          rw [evalPureInt_const] at h0; peel_monad at h0; subst h0
          have := ha.1 loA nLo h1 hLo'; have := ha.2 hiA nHi h2 hHi'
          rcases hAbs.2 with hEq | hEq <;> rw [hEq] <;> (simp [evalIntBinOp]; omega)
        | _ => exact endpointBounds_all
termination_by e => sizeOf e

/-! ### Shape & Monotonicity of `rawBoundsOfExpr` vs. `Correctness.evalExprBounds` -/

/-- The syntactic presence (`isSome`) of endpoints produced by `rawBoundsOfExpr` matches
    `Correctness.evalExprBounds` exactly whenever every `dimBounds` entry is bounded. -/
theorem rawBoundsOfExpr_shape {fnEnv : PureExprEnv} {ρ : Env}
    {symDimBounds : Var → Option IntervalExpr} {concDimBounds : Var → Option Interval}
    (hDom : ∀ v, (symDimBounds v).isSome = (concDimBounds v).isSome)
    (hBnd : ∀ v iv, symDimBounds v = some iv → isBoundedInterval iv = true) :
    ∀ (e : Expr) {r₂ : Option Int × Option Int},
      evalExprBounds fnEnv ρ concDimBounds e = .ok r₂ →
      (rawBoundsOfExpr symDimBounds e).min.isSome = r₂.1.isSome ∧
      (rawBoundsOfExpr symDimBounds e).max.isSome = r₂.2.isSome
  | e, r₂, hr₂ => by
    by_cases hUse : exprUsesVarPred (fun v => (concDimBounds v).isSome) e = false
    · rw [rawBoundsOfExpr_of_not_uses _ _ ((exprUsesVarPred_congr hDom e).trans hUse)]
      rw [evalExprBounds_of_not_uses _ _ _ _ hUse] at hr₂; peel_monad at hr₂; rcases hr₂ with ⟨_, _, rfl⟩; simp
    · simp only [Bool.not_eq_false] at hUse
      have hUseS : exprUsesVarPred (fun v => (symDimBounds v).isSome) e = true := (exprUsesVarPred_congr hDom e).trans hUse
      cases e
      all_goals try (simp [exprUsesVarPred] at hUse; done)
      all_goals (unfold rawBoundsOfExpr; unfold evalExprBounds at hr₂; simp only [hUse, hUseS, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢)
      all_goals try (peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all])
      case var sym =>
        have hD := hDom sym
        cases h1 : symDimBounds sym <;> cases h2 : concDimBounds sym <;> simp_all
        · peel_monad at hr₂; rcases hr₂ with ⟨_, _, rfl⟩; simp
        · subst hr₂; have hb := hBnd sym _ h1; simp [isBoundedInterval] at hb; simp [hb.1, hb.2]
      case binOp op a b =>
        cases op with
        | add | sub | min | max =>
          peel_monad at hr₂; rcases hr₂ with ⟨ia, ha, ib, hb, rfl⟩
          obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha
          obtain ⟨hb1, hb2⟩ := rawBoundsOfExpr_shape hDom hBnd b hb
          simp [isSome_bind_map, ha1, ha2, hb1, hb2]
        | mul =>
          dsimp only at hr₂ ⊢; peel_monad at hr₂; rcases hr₂ with ⟨⟨ia1, ia2⟩, ha, ⟨ib1, ib2⟩, hb, hr₂⟩
          obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha
          obtain ⟨hb1, hb2⟩ := rawBoundsOfExpr_shape hDom hBnd b hb
          cases h1 : (rawBoundsOfExpr symDimBounds a).min <;> cases ia1 <;> simp only [h1, Option.isSome_none, Option.isSome_some] at ha1 ⊢ <;>
            try first | contradiction | (peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all])
          cases h2 : (rawBoundsOfExpr symDimBounds a).max <;> cases ia2 <;> simp only [h2, Option.isSome_none, Option.isSome_some] at ha2 ⊢ <;>
            try first | contradiction | (peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all])
          cases h3 : (rawBoundsOfExpr symDimBounds b).min <;> cases ib1 <;> simp only [h3, Option.isSome_none, Option.isSome_some] at hb1 ⊢ <;>
            try first | contradiction | (peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all])
          cases h4 : (rawBoundsOfExpr symDimBounds b).max <;> cases ib2 <;> simp only [h4, Option.isSome_none, Option.isSome_some] at hb2 ⊢ <;>
            first | contradiction | (peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all])
        | div =>
          cases b with
          | const c =>
            by_cases hc : c > 0 <;> simp only [hc, ↓reduceIte] at hr₂ ⊢
            · peel_monad at hr₂; rcases hr₂ with ⟨ia, ha, rfl⟩; obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha; simp [ha1, ha2]
            · peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all]
          | _ => peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all]
        | mod =>
          cases b with
          | const c => by_cases hc : c > 0 <;> (simp only [hc, ↓reduceIte] at hr₂ ⊢; peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all])
          | _ => peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all]
        | eq | ne | lt | le | and | or => peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all]
      case select c t f =>
        peel_monad at hr₂; rcases hr₂ with ⟨it, ht, if_, hf, rfl⟩
        obtain ⟨ht1, ht2⟩ := rawBoundsOfExpr_shape hDom hBnd t ht
        obtain ⟨hf1, hf2⟩ := rawBoundsOfExpr_shape hDom hBnd f hf
        simp [intervalExpr_union_eq, optIntervalUnion_eq, isSome_bind_map, ht1, ht2, hf1, hf2]
      case intrinsic fn args =>
        cases fn with
        | abs =>
          cases args with | nil => peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all] | cons a? rest =>
          cases a? with | none => peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all] | some a =>
          cases rest with | cons _ _ => peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all] | nil =>
          peel_monad at hr₂; rcases hr₂ with ⟨⟨ia1, ia2⟩, ha, hr₂⟩
          obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha
          cases h1 : (rawBoundsOfExpr symDimBounds a).min <;> cases ia1 <;>
            cases h2 : (rawBoundsOfExpr symDimBounds a).max <;> cases ia2 <;> simp_all <;> (subst hr₂; simp)
        | _ => peel_monad at hr₂; subst hr₂; simp [IntervalExpr.all]
termination_by e => sizeOf e

private abbrev MonoRel (fnEnv : PureExprEnv) (ρ : Env) (iv : IntervalExpr) (r₂ : Option Int × Option Int) : Prop :=
  ∃ r₁, evalPureInterval fnEnv ρ iv = .ok r₁ ∧ r₁.1.isSome = r₂.1.isSome ∧ r₁.2.isSome = r₂.2.isSome ∧
    (∀ lo₁ lo₂, r₁.1 = some lo₁ → r₂.1 = some lo₂ → lo₂ ≤ lo₁) ∧
    (∀ hi₁ hi₂, r₁.2 = some hi₁ → r₂.2 = some hi₂ → hi₁ ≤ hi₂) ∧
    (∀ lo₁ hi₁, r₁.1 = some lo₁ → r₁.2 = some hi₁ → lo₁ ≤ hi₁)

section MonoHelpers
variable {fnEnv : PureExprEnv} {ρ : Env}

private theorem evalPureInterval_mapOptBinOp {op : BinOp} {a? b? : Option Expr} {va? vb? : Option Int}
    (ha : OptEndpointEval fnEnv ρ a? va?) (hb : OptEndpointEval fnEnv ρ b? vb?) (hpb : ∀ e, b? = some e → isPureExpr e = true) :
    OptEndpointEval fnEnv ρ (a?.bind (fun x => b?.map (.binOp op x ·))) (va?.bind (fun x => vb?.map (evalIntBinOp op x ·))) := by
  unfold OptEndpointEval at ha hb ⊢
  cases a? <;> cases b? <;> cases va? <;> cases vb? <;> simp only at ha hb ⊢
  all_goals first | trivial | exact evalPureInt_binOp (hpb _ rfl) ha hb

private theorem monoRel_all : MonoRel fnEnv ρ IntervalExpr.all (none, none) :=
  ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩

private theorem monoRel_point {e : Expr} {v : Int} (he : evalPureInt fnEnv ρ e = .ok v) :
    MonoRel fnEnv ρ ⟨some e, some e⟩ (some v, some v) :=
  ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩

private theorem optPair_mono_helper {opLo opHi : BinOp} {ea1 eb1 ea2 eb2 : Option Expr} {va1 vb1 va2 vb2 wa1 wb1 wa2 wb2 : Option Int}
    (ha1 : OptEndpointEval fnEnv ρ ea1 va1) (hb1 : OptEndpointEval fnEnv ρ eb1 vb1)
    (ha2 : OptEndpointEval fnEnv ρ ea2 va2) (hb2 : OptEndpointEval fnEnv ρ eb2 vb2)
    (hpb1 : ∀ e, eb1 = some e → isPureExpr e = true) (hpb2 : ∀ e, eb2 = some e → isPureExpr e = true)
    (hS1 : va1.isSome = wa1.isSome) (hS2 : vb1.isSome = wb1.isSome) (hS3 : va2.isSome = wa2.isSome) (hS4 : vb2.isSome = wb2.isSome)
    (hLo : ∀ a₁ a₂ b₁ b₂, va1 = some a₁ → wa1 = some a₂ → vb1 = some b₁ → wb1 = some b₂ → evalIntBinOp opLo a₂ b₂ ≤ evalIntBinOp opLo a₁ b₁)
    (hHi : ∀ a₁ a₂ b₁ b₂, va2 = some a₁ → wa2 = some a₂ → vb2 = some b₁ → wb2 = some b₂ → evalIntBinOp opHi a₁ b₁ ≤ evalIntBinOp opHi a₂ b₂)
    (hOrd : ∀ a₁ a₂ b₁ b₂, va1 = some a₁ → va2 = some a₂ → vb1 = some b₁ → vb2 = some b₂ → evalIntBinOp opLo a₁ b₁ ≤ evalIntBinOp opHi a₂ b₂) :
    MonoRel fnEnv ρ ⟨ea1.bind (fun x => eb1.map (.binOp opLo x ·)), ea2.bind (fun x => eb2.map (.binOp opHi x ·))⟩
      (wa1.bind (fun x => wb1.map (evalIntBinOp opLo x ·)), wa2.bind (fun x => wb2.map (evalIntBinOp opHi x ·))) := by
  refine ⟨(va1.bind (fun x => vb1.map (evalIntBinOp opLo x ·)), va2.bind (fun x => vb2.map (evalIntBinOp opHi x ·))),
    (evalPureInterval_iff ..).mpr ⟨evalPureInterval_mapOptBinOp ha1 hb1 hpb1, evalPureInterval_mapOptBinOp ha2 hb2 hpb2⟩,
    by simp [isSome_bind_map, hS1, hS2], by simp [isSome_bind_map, hS3, hS4], ?_, ?_, ?_⟩
  all_goals (intro _ _ h1 h2; peel_monad at h1 h2; rcases h1 with ⟨_, h1a, _, h1b, rfl⟩; rcases h2 with ⟨_, h2a, _, h2b, rfl⟩)
  · exact hLo _ _ _ _ h1a h2a h1b h2b
  · exact hHi _ _ _ _ h1a h2a h1b h2b
  · exact hOrd _ _ _ _ h1a h2a h1b h2b

private theorem binOp_mono_helper {opLo opHi : BinOp} {ia ib : IntervalExpr} {ia₂ ib₂ : Option Int × Option Int}
    (hbSafe : IntervalSafe (fun _ => True) ib)
    (hLo : ∀ a₁ a₂ b₁ b₂, a₂ ≤ a₁ → b₂ ≤ b₁ → evalIntBinOp opLo a₂ b₂ ≤ evalIntBinOp opLo a₁ b₁)
    (hHi : ∀ a₁ a₂ b₁ b₂, a₁ ≤ a₂ → b₁ ≤ b₂ → evalIntBinOp opHi a₁ b₁ ≤ evalIntBinOp opHi a₂ b₂)
    (hOrd : ∀ a₁ a₂ b₁ b₂, a₁ ≤ a₂ → b₁ ≤ b₂ → evalIntBinOp opLo a₁ b₁ ≤ evalIntBinOp opHi a₂ b₂)
    (hA : MonoRel fnEnv ρ ia ia₂) (hB : MonoRel fnEnv ρ ib ib₂) :
    MonoRel fnEnv ρ ⟨ia.min.bind (fun x => ib.min.map (.binOp opLo x ·)), ia.max.bind (fun x => ib.max.map (.binOp opHi x ·))⟩
      (ia₂.1.bind (fun x => ib₂.1.map (evalIntBinOp opLo x ·)), ia₂.2.bind (fun x => ib₂.2.map (evalIntBinOp opHi x ·))) := by
  rcases hA with ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩; rcases hB with ⟨ib₁, hib₁, hibS1, hibS2, hibLo, hibHi, hibOrd⟩
  have ⟨ha1, ha2⟩ := (evalPureInterval_iff ..).mp hia₁; have ⟨hb1, hb2⟩ := (evalPureInterval_iff ..).mp hib₁
  exact optPair_mono_helper ha1 hb1 ha2 hb2 (fun _ h => (hbSafe.1 _ h).1) (fun _ h => (hbSafe.2 _ h).1) hiaS1 hibS1 hiaS2 hibS2
    (fun _ _ _ _ h1 h2 h3 h4 => hLo _ _ _ _ (hiaLo _ _ h1 h2) (hibLo _ _ h3 h4))
    (fun _ _ _ _ h1 h2 h3 h4 => hHi _ _ _ _ (hiaHi _ _ h1 h2) (hibHi _ _ h3 h4))
    (fun _ _ _ _ h1 h2 h3 h4 => hOrd _ _ _ _ (hiaOrd _ _ h1 h2) (hibOrd _ _ h3 h4))

private theorem evalPureInt_fourCorners {op : BinOp} {a₁ a₂ b₁ b₂ : Expr} {na1 na2 nb1 nb2 : Int}
    (pa1 : isPureExpr a₁ = true) (pa2 : isPureExpr a₂ = true) (pb1 : isPureExpr b₁ = true) (pb2 : isPureExpr b₂ = true)
    (ha1 : evalPureInt fnEnv ρ a₁ = .ok na1) (ha2 : evalPureInt fnEnv ρ a₂ = .ok na2)
    (hb1 : evalPureInt fnEnv ρ b₁ = .ok nb1) (hb2 : evalPureInt fnEnv ρ b₂ = .ok nb2) :
    evalPureInt fnEnv ρ (.binOp op (.binOp op (.binOp .mul a₁ b₁) (.binOp .mul a₁ b₂))
      (.binOp op (.binOp .mul a₂ b₁) (.binOp .mul a₂ b₂))) =
      .ok (evalIntBinOp op (evalIntBinOp op (na1 * nb1) (na1 * nb2)) (evalIntBinOp op (na2 * nb1) (na2 * nb2))) := by
  have hm1 := evalPureInt_binOp (op := op) (by simp [isPureExpr, pa1, pb2])
    (evalPureInt_binOp (op := .mul) pb1 ha1 hb1) (evalPureInt_binOp (op := .mul) pb2 ha1 hb2)
  have hm2 := evalPureInt_binOp (op := op) (by simp [isPureExpr, pa2, pb2])
    (evalPureInt_binOp (op := .mul) pb1 ha2 hb1) (evalPureInt_binOp (op := .mul) pb2 ha2 hb2)
  simpa [evalIntBinOp] using evalPureInt_binOp (op := op) (by simp [isPureExpr, pa2, pb1, pb2]) hm1 hm2

private theorem mul_mono_helper {ia ib : IntervalExpr} {ia₂ ib₂ r₂ : Option Int × Option Int}
    (hr₂ : (match ia₂, ib₂ with
      | (some a₁, some a₂), (some b₁, some b₂) =>
        Except.ok (some (min (min (a₁ * b₁) (a₁ * b₂)) (min (a₂ * b₁) (a₂ * b₂))),
                   some (max (max (a₁ * b₁) (a₁ * b₂)) (max (a₂ * b₁) (a₂ * b₂))))
      | _, _ => Except.ok (none, none)) = Except.ok (ε := EvalError) r₂)
    (haSafe : IntervalSafe (fun _ => True) ia) (hbSafe : IntervalSafe (fun _ => True) ib)
    (hA : MonoRel fnEnv ρ ia ia₂) (hB : MonoRel fnEnv ρ ib ib₂) :
    MonoRel fnEnv ρ (match ia.min, ia.max, ib.min, ib.max with
      | some a₁, some a₂, some b₁, some b₂ =>
        ⟨some (Expr.min (Expr.min (Expr.mul a₁ b₁) (Expr.mul a₁ b₂)) (Expr.min (Expr.mul a₂ b₁) (Expr.mul a₂ b₂))),
         some (Expr.max (Expr.max (Expr.mul a₁ b₁) (Expr.mul a₁ b₂)) (Expr.max (Expr.mul a₂ b₁) (Expr.mul a₂ b₂)))⟩
      | _, _, _, _ => IntervalExpr.all) r₂ := by
  rcases hA with ⟨⟨a1, a2⟩, hia, haS1, haS2, haLo, haHi, haOrd⟩; rcases hB with ⟨⟨b1, b2⟩, hib, hbS1, hbS2, hbLo, hbHi, hbOrd⟩
  rcases ia with ⟨ea1, ea2⟩; rcases ib with ⟨eb1, eb2⟩; rcases ia₂ with ⟨a1', a2'⟩; rcases ib₂ with ⟨b1', b2'⟩
  have ⟨h1, h2⟩ := (evalPureInterval_iff ..).mp hia; have ⟨h3, h4⟩ := (evalPureInterval_iff ..).mp hib
  rcases ea1 with _ | ea1 <;> rcases a1 with _ | na1 <;> rcases a1' with _ | a1' <;>
    simp [OptEndpointEval] at h1 haS1 <;> try (peel_monad at hr₂; subst hr₂; exact monoRel_all)
  rcases ea2 with _ | ea2 <;> rcases a2 with _ | na2 <;> rcases a2' with _ | a2' <;>
    simp [OptEndpointEval] at h2 haS2 <;> try (peel_monad at hr₂; subst hr₂; exact monoRel_all)
  rcases eb1 with _ | eb1 <;> rcases b1 with _ | nb1 <;> rcases b1' with _ | b1' <;>
    simp [OptEndpointEval] at h3 hbS1 <;> try (peel_monad at hr₂; subst hr₂; exact monoRel_all)
  rcases eb2 with _ | eb2 <;> rcases b2 with _ | nb2 <;> rcases b2' with _ | b2' <;>
    simp [OptEndpointEval] at h4 hbS2 <;> try (peel_monad at hr₂; subst hr₂; exact monoRel_all)
  peel_monad at hr₂; subst hr₂
  have hloE := evalPureInt_fourCorners (op := .min) (haSafe.1 _ rfl).1 (haSafe.2 _ rfl).1 (hbSafe.1 _ rfl).1 (hbSafe.2 _ rfl).1 h1 h2 h3 h4
  have hhiE := evalPureInt_fourCorners (op := .max) (haSafe.1 _ rfl).1 (haSafe.2 _ rfl).1 (hbSafe.1 _ rfl).1 (hbSafe.2 _ rfl).1 h1 h2 h3 h4
  simp only [evalIntBinOp] at hloE hhiE
  have hmono := mul_four_corners_mono (haLo _ _ rfl rfl) (haOrd _ _ rfl rfl) (haHi _ _ rfl rfl) (hbLo _ _ rfl rfl) (hbOrd _ _ rfl rfl) (hbHi _ _ rfl rfl)
  exact ⟨(some _, some _), (evalPureInterval_iff ..).mpr ⟨hloE, hhiE⟩, rfl, rfl,
    fun _ _ hA hB => by peel_monad at hA hB; subst hA hB; exact hmono.1,
    fun _ _ hA hB => by peel_monad at hA hB; subst hA hB; exact hmono.2,
    fun _ _ hA hB => by peel_monad at hA hB; subst hA hB; omega⟩

private theorem div_mono_helper {ia : IntervalExpr} {ia₂ : Option Int × Option Int} {c : Int}
    (hc : c > 0) (hA : MonoRel fnEnv ρ ia ia₂) :
    MonoRel fnEnv ρ ⟨ia.min.map (Expr.div · (.const c)), ia.max.map (Expr.div · (.const c))⟩
      (ia₂.1.map (slinkyDiv · c), ia₂.2.map (slinkyDiv · c)) := by
  rcases hA with ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩; have hia' := (evalPureInterval_iff ..).mp hia₁
  have hMap : ∀ {e? v?}, OptEndpointEval fnEnv ρ e? v? →
      OptEndpointEval fnEnv ρ (e?.map (Expr.div · (.const c))) (v?.map (slinkyDiv · c)) := by
    intro e? v? h; cases e? <;> cases v? <;> simp only [OptEndpointEval] at h ⊢
    all_goals first | trivial | simpa [Expr.div, evalIntBinOp] using evalPureInt_binOp (op := .div) rfl h (evalPureInt_const fnEnv ρ c)
  refine ⟨(ia₁.1.map (slinkyDiv · c), ia₁.2.map (slinkyDiv · c)),
    (evalPureInterval_iff ..).mpr ⟨hMap hia'.1, hMap hia'.2⟩, by simp [hiaS1], by simp [hiaS2], ?_, ?_, ?_⟩
  all_goals (intro _ _ h1 h2; peel_monad at h1 h2; rcases h1 with ⟨_, h1, rfl⟩; rcases h2 with ⟨_, h2, rfl⟩)
  · exact slinkyDiv_mono (hiaLo _ _ h1 h2) hc
  · exact slinkyDiv_mono (hiaHi _ _ h1 h2) hc
  · exact slinkyDiv_mono (hiaOrd _ _ h1 h2) hc

private theorem abs_mono_helper {ia : IntervalExpr} {ia₂ r₂ : Option Int × Option Int}
    (hr₂ : (match ia₂ with | (some lo, some hi) => Except.ok (some 0, some (max (-lo) hi)) | _ => Except.ok (some 0, none)) =
      Except.ok (ε := EvalError) r₂)
    (haSafe : IntervalSafe (fun _ => True) ia) (hA : MonoRel fnEnv ρ ia ia₂) :
    MonoRel fnEnv ρ (match ia.min, ia.max with
      | some lo, some hi => ⟨some (.const 0), some (Expr.max (Expr.sub (.const 0) lo) hi)⟩
      | _, _ => ⟨some (.const 0), none⟩) r₂ := by
  rcases hA with ⟨⟨a1, a2⟩, hia, haS1, haS2, haLo, haHi, haOrd⟩
  rcases ia with ⟨ea1, ea2⟩; rcases ia₂ with ⟨a1', a2'⟩; have ⟨h1, h2⟩ := (evalPureInterval_iff ..).mp hia
  have hUnb : MonoRel fnEnv ρ ⟨some (.const 0), none⟩ (some 0, none) :=
    ⟨(some 0, none), (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
  rcases ea1 with _ | loA <;> rcases a1 with _ | nlo <;> rcases a1' with _ | lo2 <;>
    simp [OptEndpointEval] at h1 haS1 <;> try (peel_monad at hr₂; subst hr₂; exact hUnb)
  rcases ea2 with _ | hiA <;> rcases a2 with _ | nhi <;> rcases a2' with _ | hi2 <;>
    simp [OptEndpointEval] at h2 haS2 <;> try (peel_monad at hr₂; subst hr₂; exact hUnb)
  peel_monad at hr₂; subst hr₂
  have hmax := evalPureInt_binOp (op := .max) (haSafe.2 _ rfl).1
    (evalPureInt_binOp (op := .sub) (haSafe.1 _ rfl).1 (evalPureInt_const fnEnv ρ 0) h1) h2
  have := haLo _ _ rfl rfl; have := haHi _ _ rfl rfl; have := haOrd _ _ rfl rfl
  exact ⟨(some 0, some (max (-nlo) nhi)),
    (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., by simpa [Expr.max, Expr.sub, evalIntBinOp] using hmax⟩,
    rfl, rfl, fun _ _ hA hB => by peel_monad at hA hB; omega,
    fun _ _ hA hB => by peel_monad at hA hB; omega, fun _ _ hA hB => by peel_monad at hA hB; omega⟩

end MonoHelpers

/-- **Monotonicity of `rawBoundsOfExpr` against `Correctness.evalExprBounds`** on non-empty
    dimension intervals. -/
theorem rawBoundsOfExpr_mono {fnEnv : PureExprEnv} {ρ : Env}
    {symDimBounds : Var → Option IntervalExpr} {concDimBounds : Var → Option Interval}
    (hDom : ∀ v, (symDimBounds v).isSome = (concDimBounds v).isSome)
    (hDimSafe : ∀ v iv, symDimBounds v = some iv → IntervalSafe (fun _ => True) iv) :
    ∀ (e : Expr) {r₂ : Option Int × Option Int},
      isPureExpr e = true →
      exprHasNoBufField e = true →
      (∀ v ivE ivC,
        exprUsesVarPred (· == v) e = true →
        symDimBounds v = some ivE → concDimBounds v = some ivC →
        ∃ lo₁ hi₁, evalPureInterval fnEnv ρ ivE = .ok (some lo₁, some hi₁) ∧
          ivC.min ≤ lo₁ ∧ lo₁ ≤ hi₁ ∧ hi₁ ≤ ivC.max) →
      evalExprBounds fnEnv ρ concDimBounds e = .ok r₂ →
      ∃ r₁, evalPureInterval fnEnv ρ (rawBoundsOfExpr symDimBounds e) = .ok r₁ ∧
        r₁.1.isSome = r₂.1.isSome ∧ r₁.2.isSome = r₂.2.isSome ∧
        (∀ lo₁ lo₂, r₁.1 = some lo₁ → r₂.1 = some lo₂ → lo₂ ≤ lo₁) ∧
        (∀ hi₁ hi₂, r₁.2 = some hi₁ → r₂.2 = some hi₂ → hi₁ ≤ hi₂) ∧
        (∀ lo₁ hi₁, r₁.1 = some lo₁ → r₁.2 = some hi₁ → lo₁ ≤ hi₁)
  | e, r₂, hp, hnb, hRel, hr₂ => by
    by_cases hUse : exprUsesVarPred (fun v => (concDimBounds v).isSome) e = false
    · rw [rawBoundsOfExpr_of_not_uses _ _ ((exprUsesVarPred_congr hDom e).trans hUse)]
      rw [evalExprBounds_of_not_uses _ _ _ _ hUse] at hr₂
      split_ok hr₂ : evalPureInt fnEnv ρ e => v, he; peel_monad at hr₂; subst hr₂; exact monoRel_point he
    · simp only [Bool.not_eq_false] at hUse
      have hUseS : exprUsesVarPred (fun v => (symDimBounds v).isSome) e = true := (exprUsesVarPred_congr hDom e).trans hUse
      cases e
      all_goals try (simp [exprUsesVarPred] at hUse; done)
      all_goals (unfold rawBoundsOfExpr; unfold evalExprBounds at hr₂; simp only [hUse, hUseS, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢)
      all_goals try (peel_monad at hr₂; subst hr₂; exact monoRel_all)
      case var sym =>
        have hD := hDom sym
        cases h1 : symDimBounds sym <;> cases h2 : concDimBounds sym
        · simp only [h2] at hr₂; split_ok hr₂ : evalPureInt fnEnv ρ (.var sym) => v, he; peel_monad at hr₂; subst hr₂; exact monoRel_point he
        · simp [h1, h2] at hD
        · simp [h1, h2] at hD
        · simp only [h2] at hr₂; peel_monad at hr₂; subst hr₂
          obtain ⟨lo₁, hi₁, hev, hle1, hle2, hle3⟩ := hRel sym _ _ (by simp [exprUsesVarPred]) h1 h2
          exact ⟨(some lo₁, some hi₁), hev, rfl, rfl, fun _ _ ha hb => by peel_monad at ha hb; omega,
            fun _ _ ha hb => by peel_monad at ha hb; omega, fun _ _ ha hb => by peel_monad at ha hb; omega⟩
      case binOp op a b =>
        simp only [isPureExpr, exprHasNoBufField, Bool.and_eq_true] at hp hnb
        have haSafe := rawBoundsOfExpr_safe hDimSafe a hp.1 hnb.1 (fun _ _ _ => trivial)
        have hbSafe := rawBoundsOfExpr_safe hDimSafe b hp.2 hnb.2 (fun _ _ _ => trivial)
        have hRelA := fun v ivE ivC (hv : exprUsesVarPred (· == v) a = true) => hRel v ivE ivC (by simp [exprUsesVarPred, hv])
        have hRelB := fun v ivE ivC (hv : exprUsesVarPred (· == v) b = true) => hRel v ivE ivC (by simp [exprUsesVarPred, hv])
        cases op with
        | add | min | max =>
          peel_monad at hr₂; rcases hr₂ with ⟨ia₂, ha, ib₂, hb, rfl⟩
          exact binOp_mono_helper hbSafe (by intros; simp [evalIntBinOp]; omega) (by intros; simp [evalIntBinOp]; omega)
            (by intros; simp [evalIntBinOp]; omega) (rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha)
            (rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb)
        | sub =>
          peel_monad at hr₂; rcases hr₂ with ⟨ia₂, ha, ib₂, hb, rfl⟩
          obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha
          obtain ⟨ib₁, hib₁, hibS1, hibS2, hibLo, hibHi, hibOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb
          have ⟨ha1, ha2⟩ := (evalPureInterval_iff ..).mp hia₁; have ⟨hb1, hb2⟩ := (evalPureInterval_iff ..).mp hib₁
          exact optPair_mono_helper (opLo := .sub) (opHi := .sub) ha1 hb2 ha2 hb1 (fun _ h => (hbSafe.2 _ h).1) (fun _ h => (hbSafe.1 _ h).1)
            hiaS1 hibS2 hiaS2 hibS1
            (fun _ _ _ _ h1 h2 h3 h4 => by have := hiaLo _ _ h1 h2; have := hibHi _ _ h3 h4; simp [evalIntBinOp]; omega)
            (fun _ _ _ _ h1 h2 h3 h4 => by have := hiaHi _ _ h1 h2; have := hibLo _ _ h3 h4; simp [evalIntBinOp]; omega)
            (fun _ _ _ _ h1 h2 h3 h4 => by have := hiaOrd _ _ h1 h2; have := hibOrd _ _ h4 h3; simp [evalIntBinOp]; omega)
        | mul =>
          peel_monad at hr₂; rcases hr₂ with ⟨ia₂, ha, ib₂, hb, hr₂⟩
          exact mul_mono_helper hr₂ haSafe hbSafe (rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha)
            (rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb)
        | div =>
          cases b with
          | const c =>
            by_cases hc : c > 0 <;> simp only [hc, ↓reduceIte] at hr₂ ⊢
            · peel_monad at hr₂; rcases hr₂ with ⟨ia₂, ha, rfl⟩; exact div_mono_helper hc (rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha)
            · peel_monad at hr₂; subst hr₂; exact monoRel_all
          | _ => peel_monad at hr₂; subst hr₂; exact monoRel_all
        | mod =>
          cases b with
          | const c =>
            by_cases hc : c > 0 <;> simp only [hc, ↓reduceIte] at hr₂ ⊢
            · peel_monad at hr₂; subst hr₂
              exact ⟨(some 0, some (c - 1)), (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., evalPureInt_const ..⟩,
                rfl, rfl, by simp, by simp, fun _ _ h1 h2 => by peel_monad at h1 h2; omega⟩
            · peel_monad at hr₂; subst hr₂; exact monoRel_all
          | _ => peel_monad at hr₂; subst hr₂; exact monoRel_all
        | eq | ne | lt | le | and | or => peel_monad at hr₂; subst hr₂; exact monoRel_all
      case select c t f =>
        simp only [isPureExpr, exprHasNoBufField, Bool.and_eq_true] at hp hnb
        peel_monad at hr₂; rcases hr₂ with ⟨it₂, ht, if₂, hf, rfl⟩; rw [intervalExpr_union_eq, optIntervalUnion_eq]
        exact binOp_mono_helper (opLo := .min) (opHi := .max) (rawBoundsOfExpr_safe hDimSafe f hp.2 hnb.2 (fun _ _ _ => trivial))
          (by intros; simp [evalIntBinOp]; omega) (by intros; simp [evalIntBinOp]; omega) (by intros; simp [evalIntBinOp]; omega)
          (rawBoundsOfExpr_mono hDom hDimSafe t hp.1.2 hnb.1.2 (fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, hv])) ht)
          (rawBoundsOfExpr_mono hDom hDimSafe f hp.2 hnb.2 (fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, hv])) hf)
      case intrinsic fn args =>
        cases fn with
        | abs =>
          cases args with | nil => peel_monad at hr₂; subst hr₂; exact monoRel_all | cons a? rest =>
          cases a? with | none => peel_monad at hr₂; subst hr₂; exact monoRel_all | some a =>
          cases rest with | cons _ _ => peel_monad at hr₂; subst hr₂; exact monoRel_all | nil =>
          simp only [isPureExpr, isPureIntrinsic, isPureExprOptList, exprHasNoBufField, exprHasNoBufFieldOptList, Bool.true_and, Bool.and_true] at hp hnb
          peel_monad at hr₂; rcases hr₂ with ⟨ia₂, ha, hr₂⟩
          exact abs_mono_helper hr₂ (rawBoundsOfExpr_safe hDimSafe a hp hnb (fun _ _ _ => trivial))
            (rawBoundsOfExpr_mono hDom hDimSafe a hp hnb
              (fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, exprUsesVarPredOptList, hv])) ha)
        | _ => peel_monad at hr₂; subst hr₂; exact monoRel_all
termination_by e => sizeOf e

/-! ### Sanitization Preservation of `Correctness.evalExprBounds` -/

theorem sanitizeLets_locals_sub {san san' : Sanitizer} {locals locals' : List Var} :
    ∀ {lets lets' : List (Var × Expr)},
      sanitizeLets san locals lets = .ok (lets', locals', san') →
      ∀ v ∈ locals, v ∈ locals'
  | [], _, h, v, hv => by simp only [sanitizeLets] at h; peel_monad at h; rcases h with ⟨_, rfl, _⟩; exact hv
  | (_, _) :: _, _, h, v, hv => by
    simp only [sanitizeLets] at h; split at h; · simp at h
    split at h; · simp at h
    peel_monad at h; rcases h with ⟨⟨_, _⟩, _, ⟨_, _, _⟩, hrest, _, rfl, _⟩
    exact sanitizeLets_locals_sub hrest v (List.mem_cons_of_mem _ hv)

private theorem hpLoc_extends_sub {san san₁ : Sanitizer} {locals locals₁ : List Var} {p : Var → Bool}
    (hext : san.Extends san₁) (hsub : ∀ v ∈ locals, v ∈ locals₁)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ v, p v = true → v ∈ locals₁ ∧ v.id < san₁.initVarId ∧ v ∉ san₁.externalSyms :=
  fun v hv => let ⟨hl, hlt, hne⟩ := hpLoc v hv; ⟨hsub v hl, hext.init_eq ▸ hlt, hext.ext_eq ▸ hne⟩

private theorem hpLoc_extends {san san₁ : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hext : san.Extends san₁) (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ v, p v = true → v ∈ locals ∧ v.id < san₁.initVarId ∧ v ∉ san₁.externalSyms :=
  hpLoc_extends_sub hext (fun _ => id) hpLoc

private theorem pred_fresh_false {san : Sanitizer} {locals : List Var} {p : Var → Bool} (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) : p ⟨san.nextVarId⟩ = false := by
  cases hp : p ⟨san.nextVarId⟩ with | false => rfl | true => have h1 := (hpLoc _ hp).2.1; have h2 := hwf.init_le; dsimp at h1; omega

private theorem pred_ext_false {san : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) {sym : Var} (hExt : sym ∈ san.externalSyms) :
    p sym = false := by cases hp : p sym with | false => rfl | true => exact absurd hExt (hpLoc sym hp).2.2

private theorem sanitizeExpr_bufferAt_inv {san san' : Sanitizer} {locals : List Var} {args : List (Option Expr)} {e' : Expr}
    (h : sanitizeExpr san locals (.intrinsic .bufferAt args) = .ok (e', san')) :
    ∃ sym rest coordArgs' san₁, args = some (.var sym) :: rest ∧ sym ∈ san.externalSyms ∧
      optListMentionsAny locals rest = false ∧ sanitizeOptExprList san locals rest = .ok (coordArgs', san₁) ∧ e' = .var ⟨san₁.nextVarId⟩ := by
  cases args with | nil => simp [sanitizeExpr] at h | cons hd rest =>
  cases hd with | none => simp [sanitizeExpr] at h | some a =>
  cases a with
  | var sym =>
    simp only [sanitizeExpr] at h; split at h; swap; · simp at h
    rename_i hExt; split at h; · simp at h
    rename_i hNoLoc; simp only [Bool.not_eq_true] at hNoLoc
    peel_monad at h; rcases h with ⟨⟨coordArgs', san₁⟩, h1, rfl, rfl⟩; exact ⟨sym, rest, coordArgs', san₁, rfl, hExt, hNoLoc, h1, rfl⟩
  | _ => simp [sanitizeExpr] at h

private theorem sanitizeExpr_bufUnary_inv {san san' : Sanitizer} {locals : List Var} {fn : Intrinsic}
    (hfn : fn = .bufferSizeBytes ∨ fn = .validateBuffer) {args : List (Option Expr)} {e' : Expr}
    (h : sanitizeExpr san locals (.intrinsic fn args) = .ok (e', san')) :
    ∃ sym, args = [some (.var sym)] ∧ sym ∈ san.externalSyms ∧ e' = .var ⟨san.nextVarId⟩ := by
  rcases hfn with rfl | rfl <;> (
    cases args with | nil => simp [sanitizeExpr] at h | cons hd rest =>
    cases hd with | none => simp [sanitizeExpr] at h | some a =>
    cases a with
    | var sym =>
      cases rest with | cons _ _ => simp [sanitizeExpr] at h | nil =>
      simp only [sanitizeExpr] at h; split at h; swap; · simp at h
      rename_i hExt; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨sym, rfl, hExt, rfl⟩
    | _ => simp [sanitizeExpr] at h)

mutual

/-- Sanitizing an expression preserves `exprUsesVarPred p` whenever every variable satisfying `p`
    lies in `locals` (with `v.id < san.initVarId` and `v ∉ san.externalSyms`). -/
theorem sanitizeExpr_usesVarPred_eq {san san' : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (e : Expr) {e' : Expr},
      (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') →
      exprUsesVarPred p e' = exprUsesVarPred p e
  | .var _, _, _, h => by simp only [sanitizeExpr] at h; split at h; · simp at h
                          peel_monad at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .bufField _ _, _, _, h => by
    simp only [sanitizeExpr] at h; split at h; swap; · simp at h
    peel_monad at h; rcases h with ⟨rfl, rfl⟩; simp [Sanitizer.addReplacement, exprUsesVarPred, pred_fresh_false hwf hpLoc]
  | .const _, _, _, h | .constBuf _, _, _, h => by simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .letE lets body, _, heVars, h => by
    simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨⟨lets', locals', san₁⟩, h1, ⟨body', _⟩, h2, rfl, rfl⟩
    have ⟨hwf₁, hext₁, _⟩ := sanitizeLets_props lets hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
    simp [exprUsesVarPred, sanitizeLets_usesVarPred_eq hwf hpLoc lets (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1,
      sanitizeExpr_usesVarPred_eq hwf₁ (hpLoc_extends_sub hext₁ (sanitizeLets_locals_sub h1) hpLoc) body
        (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2]
  | .binOp _ a b, _, heVars, h => by
    simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨⟨a', san₁⟩, h1, ⟨b', _⟩, h2, rfl, rfl⟩
    have ⟨hwf₁, hext₁, _⟩ := sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
    simp [exprUsesVarPred, sanitizeExpr_usesVarPred_eq hwf hpLoc a (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1,
      sanitizeExpr_usesVarPred_eq hwf₁ (hpLoc_extends hext₁ hpLoc) b (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2]
  | .not a, _, heVars, h => by
    simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨⟨a', _⟩, h1, rfl, rfl⟩
    simpa [exprUsesVarPred] using sanitizeExpr_usesVarPred_eq hwf hpLoc a heVars h1
  | .select c t f, _, heVars, h => by
    simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨⟨c', san₁⟩, h1, ⟨t', san₂⟩, h2, ⟨f', _⟩, h3, rfl, rfl⟩
    have ⟨hwf₁, hext₁, _⟩ := sanitizeExpr_props c hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
    have ⟨hwf₂, hext₂, _⟩ := sanitizeExpr_props t hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
    simp [exprUsesVarPred, sanitizeExpr_usesVarPred_eq hwf hpLoc c (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1,
      sanitizeExpr_usesVarPred_eq hwf₁ (hpLoc_extends hext₁ hpLoc) t (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2,
      sanitizeExpr_usesVarPred_eq hwf₂ (hpLoc_extends (hext₁.trans hext₂) hpLoc) f
        (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3]
  | .call _ args, _, heVars, h => by
    simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨⟨args', _⟩, h1, rfl, rfl⟩
    simpa [exprUsesVarPred] using sanitizeExprList_usesVarPred_eq hwf hpLoc args heVars h1
  | .intrinsic fn args, _, heVars, h => by
    cases fn with
    | bufferAt =>
      obtain ⟨sym, rest, _, san₁, rfl, hExtSym, hNoLoc, h1, rfl⟩ := sanitizeExpr_bufferAt_inv h
      have ⟨hwf₁, hext₁, _⟩ := sanitizeOptExprList_props rest hwf (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h1
      have hRestFalse : exprUsesVarPredOptList p rest = false := by
        cases hu : exprUsesVarPredOptList p rest with | false => rfl | true =>
          obtain ⟨v, hpv, hmv⟩ := exprUsesVarPredOptList_imp_mentionsVar rest hu
          have hAny : optListMentionsAny locals rest = true := List.any_eq_true.mpr ⟨v, (hpLoc v hpv).1, hmv⟩
          simp [hAny] at hNoLoc
      simp [exprUsesVarPred, exprUsesVarPredOptList, pred_ext_false hpLoc hExtSym, hRestFalse, pred_fresh_false hwf₁ (hpLoc_extends hext₁ hpLoc)]
    | bufferSizeBytes | validateBuffer =>
      obtain ⟨sym, rfl, hExtSym, rfl⟩ := sanitizeExpr_bufUnary_inv (by simp) h
      simp [exprUsesVarPred, exprUsesVarPredOptList, pred_ext_false hpLoc hExtSym, pred_fresh_false hwf hpLoc]
    | abs | andThen | orElse =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte] at h; peel_monad at h; rcases h with ⟨⟨args', _⟩, h1, rfl, rfl⟩
      simpa [exprUsesVarPred] using sanitizeOptExprList_usesVarPred_eq hwf hpLoc args heVars h1
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor => simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_usesVarPred_eq {san san' : Sanitizer} {locals locals' : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (lets : List (Var × Expr)) {lets' : List (Var × Expr)},
      (∀ v, exprMentionsVarLets v lets = true → v.id < san.initVarId) →
      sanitizeLets san locals lets = .ok (lets', locals', san') →
      exprUsesVarPredLets p lets' = exprUsesVarPredLets p lets
  | [], _, _, h => by simp only [sanitizeLets] at h; peel_monad at h; rcases h with ⟨rfl, rfl, rfl⟩; rfl
  | (_, rhs) :: rest, _, heVars, h => by
    simp only [sanitizeLets] at h; split at h; · simp at h
    split at h; · simp at h
    peel_monad at h; rcases h with ⟨⟨rhs', san₁⟩, h1, ⟨rest', _, _⟩, h2, rfl, rfl, rfl⟩
    have ⟨hwf₁, hext₁, _⟩ := sanitizeExpr_props rhs hwf (fun v hv => heVars v (by simp [exprMentionsVarLets, hv])) h1
    simp [exprUsesVarPredLets, sanitizeExpr_usesVarPred_eq hwf hpLoc rhs (fun v hv => heVars v (by simp [exprMentionsVarLets, hv])) h1,
      sanitizeLets_usesVarPred_eq hwf₁ (hpLoc_extends_sub hext₁ (fun _ => List.mem_cons_of_mem _) hpLoc) rest
        (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarLets, hv])) h2]
termination_by lets => sizeOf lets

theorem sanitizeOptExprList_usesVarPred_eq {san san' : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      exprUsesVarPredOptList p args' = exprUsesVarPredOptList p args
  | [], _, _, h => by simp only [sanitizeOptExprList] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; rfl
  | none :: rest, _, heVars, h => by
    simp only [sanitizeOptExprList] at h; peel_monad at h; rcases h with ⟨⟨rest', _⟩, h1, rfl, rfl⟩
    simpa [exprUsesVarPredOptList] using sanitizeOptExprList_usesVarPred_eq hwf hpLoc rest heVars h1
  | some a :: rest, _, heVars, h => by
    simp only [sanitizeOptExprList] at h; peel_monad at h; rcases h with ⟨⟨a', san₁⟩, h1, ⟨rest', _⟩, h2, rfl, rfl⟩
    have ⟨hwf₁, hext₁, _⟩ := sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
    simp [exprUsesVarPredOptList, sanitizeExpr_usesVarPred_eq hwf hpLoc a (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1,
      sanitizeOptExprList_usesVarPred_eq hwf₁ (hpLoc_extends hext₁ hpLoc) rest
        (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarOptList, hv])) h2]
termination_by args => sizeOf args

theorem sanitizeExprList_usesVarPred_eq {san san' : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (args : List Expr) {args' : List Expr},
      (∀ v, exprMentionsVarList v args = true → v.id < san.initVarId) →
      sanitizeExprList san locals args = .ok (args', san') →
      exprUsesVarPredList p args' = exprUsesVarPredList p args
  | [], _, _, h => by simp only [sanitizeExprList] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; rfl
  | a :: rest, _, heVars, h => by
    simp only [sanitizeExprList] at h; peel_monad at h; rcases h with ⟨⟨a', san₁⟩, h1, ⟨rest', _⟩, h2, rfl, rfl⟩
    have ⟨hwf₁, hext₁, _⟩ := sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarList, hv])) h1
    simp [exprUsesVarPredList, sanitizeExpr_usesVarPred_eq hwf hpLoc a (fun v hv => heVars v (by simp [exprMentionsVarList, hv])) h1,
      sanitizeExprList_usesVarPred_eq hwf₁ (hpLoc_extends hext₁ hpLoc) rest
        (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarList, hv])) h2]
termination_by args => sizeOf args

end

/-- `sanitizeExpr` produces `.const c` only when its input was already `.const c`. -/
theorem sanitizeExpr_eq_const_imp {san san' : Sanitizer} {locals : List Var} {b : Expr} {c : Int}
    (h : sanitizeExpr san locals b = .ok (.const c, san')) : b = .const c := by
  cases b with
  | const k => simp only [sanitizeExpr] at h; peel_monad at h; exact h.1
  | var _ | bufField _ _ => simp only [sanitizeExpr] at h; split at h <;> simp [Sanitizer.addReplacement] at h
  | constBuf _ => simp [sanitizeExpr] at h
  | letE _ _ | binOp _ _ _ | not _ | select _ _ _ | call _ _ => simp only [sanitizeExpr] at h; peel_monad at h; simp at h
  | intrinsic fn args =>
    cases fn with
    | bufferAt => obtain ⟨_, _, _, _, _, _, _, _, he⟩ := sanitizeExpr_bufferAt_inv h; simp at he
    | bufferSizeBytes | validateBuffer => obtain ⟨_, _, _, he⟩ := sanitizeExpr_bufUnary_inv (by simp) h; simp at he
    | abs | andThen | orElse => simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte] at h; peel_monad at h; simp at h
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor => simp [sanitizeExpr, isPureIntrinsic] at h

/-- Sanitizing an expression preserves `Correctness.evalExprBounds` between `curEnv` and `rootEnv`. -/
theorem sanitizeExpr_evalExprBounds_eq {fnEnv : PureExprEnv}
    {san san' sanFull : Sanitizer} {locals : List Var}
    {rootEnv sanEnv curEnv : Env} {dimBounds : Var → Option Interval}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
    (hDimLoc : ∀ v, (dimBounds v).isSome = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (e : Expr) {e' : Expr},
      (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') →
      evalExprBounds fnEnv curEnv dimBounds e' = evalExprBounds fnEnv rootEnv dimBounds e
  | e, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc e heVars h
    by_cases hu : exprUsesVarPred (fun v => (dimBounds v).isSome) e = false
    · rw [evalExprBounds_of_not_uses _ _ _ _ (hUse.trans hu), evalExprBounds_of_not_uses _ _ _ _ hu]
      simp only [bind, Except.bind, sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
    · simp only [Bool.not_eq_false] at hu
      have hu' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = true := hUse.trans hu
      cases e
      all_goals try (simp [exprUsesVarPred] at hu; done)
      case var sym =>
        simp only [sanitizeExpr] at h; split at h; · simp at h
        rename_i hnot; peel_monad at h; rcases h with ⟨rfl, rfl⟩
        have heq := sanitizeExpr_evalPureInt_eq hwf hExt hs (e := .var sym) (e' := .var sym) heVars (by simp [sanitizeExpr, hnot])
        unfold evalExprBounds; simp only [hu, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases dimBounds sym <;> simp [bind, Except.bind, heq]
      case letE _ _ =>
        simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨_, _, _, _, rfl, rfl⟩
        unfold evalExprBounds; simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      case not _ | call _ _ =>
        simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨_, _, rfl, rfl⟩
        unfold evalExprBounds; simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      case binOp op a b =>
        simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨⟨a', san₁⟩, h1, ⟨b', _⟩, h2, rfl, rfl⟩; dsimp only at hu'
        have ⟨hwf₁, hext₁, _⟩ := sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have ⟨_, hext₂, _⟩ := sanitizeExpr_props b hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        have ha := sanitizeExpr_evalExprBounds_eq hwf (hext₂.trans hExt) hs hDimLoc a
          (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have hb := sanitizeExpr_evalExprBounds_eq hwf₁ hExt hs (hpLoc_extends hext₁ hDimLoc) b
          (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        unfold evalExprBounds; simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases op with
        | add | sub | min | max | mul => simp only [bind, Except.bind, ha, hb]
        | div | mod =>
          cases b with
          | const c => simp only [sanitizeExpr] at h2; peel_monad at h2; rcases h2 with ⟨rfl, rfl⟩; simp [bind, Except.bind, ha]
          | _ => cases hb' : b' with | const c => subst hb'; exact absurd (sanitizeExpr_eq_const_imp h2) (by simp) | _ => rfl
        | eq | ne | lt | le | and | or => rfl
      case select c t f =>
        simp only [sanitizeExpr] at h; peel_monad at h; rcases h with ⟨⟨c', san₁⟩, h1, ⟨t', san₂⟩, h2, ⟨f', _⟩, h3, rfl, rfl⟩; dsimp only at hu'
        have ⟨hwf₁, hext₁, _⟩ := sanitizeExpr_props c hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have ⟨hwf₂, hext₂, _⟩ := sanitizeExpr_props t hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        have ⟨_, hext₃, _⟩ := sanitizeExpr_props f hwf₂ (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3
        unfold evalExprBounds
        simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte, bind, Except.bind,
          sanitizeExpr_evalExprBounds_eq hwf₁ (hext₃.trans hExt) hs (hpLoc_extends hext₁ hDimLoc) t
            (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2,
          sanitizeExpr_evalExprBounds_eq hwf₂ hExt hs (hpLoc_extends (hext₁.trans hext₂) hDimLoc) f
            (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3]
      case intrinsic fn args =>
        cases fn with
        | abs =>
          simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte] at h; peel_monad at h; rcases h with ⟨⟨args', _⟩, h1, rfl, rfl⟩
          dsimp only at hu'; unfold evalExprBounds; simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          cases args with
          | nil => simp only [sanitizeOptExprList] at h1; peel_monad at h1; rcases h1 with ⟨rfl, rfl⟩; rfl
          | cons a? rest =>
            cases a? with
            | none => simp only [sanitizeOptExprList] at h1; peel_monad at h1; rcases h1 with ⟨_, _, rfl, rfl⟩; rfl
            | some a =>
              simp only [sanitizeOptExprList] at h1; peel_monad at h1; rcases h1 with ⟨⟨a', _⟩, h2, ⟨r', _⟩, h3, rfl, rfl⟩
              cases rest with
              | nil =>
                simp only [sanitizeOptExprList] at h3; peel_monad at h3; rcases h3 with ⟨rfl, rfl⟩
                simp only [bind, Except.bind, sanitizeExpr_evalExprBounds_eq hwf hExt hs hDimLoc a
                  (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h2]
              | cons b? _ =>
                cases r' with
                | cons _ _ => rfl
                | nil => cases b? <;> simp only [sanitizeOptExprList] at h3 <;> peel_monad at h3 <;> simp at h3
        | andThen | orElse =>
          simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte] at h; peel_monad at h; rcases h with ⟨_, _, rfl, rfl⟩
          unfold evalExprBounds; simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        | bufferAt =>
          obtain ⟨_, rest, _, san₁, rfl, _, _, h1, rfl⟩ := sanitizeExpr_bufferAt_inv h
          have ⟨hwf₁, hext₁, _⟩ := sanitizeOptExprList_props rest hwf (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h1
          have := pred_fresh_false hwf₁ (hpLoc_extends hext₁ hDimLoc); simp [exprUsesVarPred, this] at hu'
        | bufferSizeBytes | validateBuffer =>
          obtain ⟨_, rfl, _, rfl⟩ := sanitizeExpr_bufUnary_inv (by simp) h
          have := pred_fresh_false hwf hDimLoc; simp [exprUsesVarPred, this] at hu'
        | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor => simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

end Slinky.Builder
