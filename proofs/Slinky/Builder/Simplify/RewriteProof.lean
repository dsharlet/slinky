/-
Algebraic correctness (`evalTotalInt`) and totality (`isTotalIntExpr`) proofs for all
single-step rewrite rules in `Slinky/Builder/Simplify/Rules.lean`.
-/

module

public import Slinky.Builder.Simplify.Rules

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pure Total Integer Semantics (`evalTotalInt`) & Euclidean Arithmetic Lemmas -/

/-- Total integer semantics for expressions satisfying `isTotalIntExpr`. -/
def evalTotalInt (env : Env) : Expr → Int
  | .const c => c
  | .var v => match env v with | some (.int n) => n | _ => 0
  | .bufField s fld => match env.lookupBuf s with | some b => evalBufField b fld | _ => 0
  | .binOp op a b => evalIntBinOp op (evalTotalInt env a) (evalTotalInt env b)
  | .not a => ofBool (!toBool (evalTotalInt env a))
  | .select c t f => if toBool (evalTotalInt env c) then evalTotalInt env t else evalTotalInt env f
  | .intrinsic .abs [some a] => Int.ofNat (evalTotalInt env a).natAbs
  | .intrinsic .andThen [some a, some b] =>
    ofBool (toBool (evalTotalInt env a) && toBool (evalTotalInt env b))
  | .intrinsic .orElse [some a, some b] =>
    ofBool (toBool (evalTotalInt env a) || toBool (evalTotalInt env b))
  | _ => 0

theorem evalExpr_eq_evalTotalInt {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) :
    ∀ e : Expr, isTotalIntExpr te e = true →
      evalExpr fnEnv td env st e = .ok (.int (evalTotalInt env e), st)
  | .const c, _ => by simp [evalExpr, evalTotalInt]
  | .var v, h => by
    simp only [isTotalIntExpr, List.contains_iff_mem] at h
    obtain ⟨n, hn⟩ := hOk.intOk v h
    simp [evalExpr, evalTotalInt, hn]
  | .bufField s fld, h => by
    simp only [isTotalIntExpr, List.contains_iff_mem] at h
    obtain ⟨b, hb⟩ := hOk.bufOk s h
    simp [evalExpr, evalTotalInt, Env.lookupBuf, hb, RuntimeVal.asBuf?]
  | .constBuf _, h => nomatch h
  | .letE _ _, h => nomatch h
  | .binOp op a b, h => by
    simp only [isTotalIntExpr, Bool.and_eq_true] at h
    simp only [evalExpr, evalExpr_eq_evalTotalInt hOk fnEnv td st a h.1, bind, Except.bind]
    rw [evalExpr_eq_evalTotalInt hOk fnEnv td st b h.2]
    simp [evalTotalInt, evalBinOp]
  | .not a, h => by
    simp only [isTotalIntExpr] at h
    simp only [evalExpr, evalExpr_eq_evalTotalInt hOk fnEnv td st a h,
      evalTotalInt, bind, Except.bind, RuntimeVal.isTruthy, toBool]
  | .select c t f, h => by
    simp only [isTotalIntExpr, Bool.and_eq_true] at h
    simp only [evalExpr, evalExpr_eq_evalTotalInt hOk fnEnv td st c h.1.1,
      evalTotalInt, bind, Except.bind, RuntimeVal.isTruthy, toBool]
    by_cases hB : (evalTotalInt env c != 0) = true
    · simp only [hB, ↓reduceIte]; exact evalExpr_eq_evalTotalInt hOk fnEnv td st t h.1.2
    · simp only [hB, Bool.false_eq_true, ↓reduceIte]; exact evalExpr_eq_evalTotalInt hOk fnEnv td st f h.2
  | .intrinsic fn args, h => by
    cases fn with
    | abs =>
      match args with
      | [some a] =>
        simp only [isTotalIntExpr] at h
        simp only [evalExpr, evalExpr_eq_evalTotalInt hOk fnEnv td st a h,
          evalTotalInt, bind, Except.bind]
      | [] | [none] | _ :: _ :: _ => simp [isTotalIntExpr] at h
    | andThen =>
      match args with
      | [some a, some b] =>
        simp only [isTotalIntExpr, Bool.and_eq_true] at h
        simp only [evalExpr, evalShortCircuit, evalTotalInt,
          evalExpr_eq_evalTotalInt hOk fnEnv td st a h.1,
          evalExpr_eq_evalTotalInt hOk fnEnv td st b h.2,
          bind, Except.bind, RuntimeVal.isTruthy, toBool]
        cases (evalTotalInt env a != 0) <;> cases (evalTotalInt env b != 0) <;> rfl
      | [] | [_] | none :: _ :: _ | some _ :: none :: _ | _ :: _ :: _ :: _ => simp [isTotalIntExpr] at h
    | orElse =>
      match args with
      | [some a, some b] =>
        simp only [isTotalIntExpr, Bool.and_eq_true] at h
        simp only [evalExpr, evalShortCircuit, evalTotalInt,
          evalExpr_eq_evalTotalInt hOk fnEnv td st a h.1,
          evalExpr_eq_evalTotalInt hOk fnEnv td st b h.2,
          bind, Except.bind, RuntimeVal.isTruthy, toBool]
        cases (evalTotalInt env a != 0) <;> cases (evalTotalInt env b != 0) <;> rfl
      | [] | [_] | none :: _ :: _ | some _ :: none :: _ | _ :: _ :: _ :: _ => simp [isTotalIntExpr] at h
    | bufferAt | bufferSizeBytes | validateBuffer | free | traceBegin | traceEnd
    | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor => simp [isTotalIntExpr] at h
  | .call _ _, h => nomatch h

private theorem ofBool_toBool_ofBool' (b : Bool) : ofBool (toBool (ofBool b)) = ofBool b := by
  cases b <;> rfl

theorem evalTotalInt_mkBoolean (env : Env) (e : Expr) :
    evalTotalInt env (mkBoolean e) = ofBool (toBool (evalTotalInt env e)) := by
  unfold mkBoolean
  split <;> try exact (ofBool_toBool_ofBool' _).symm
  · rfl
  · simp [Expr.ne, evalTotalInt, evalIntBinOp, toBool]

private theorem slinkyDiv_neg_one (x : Int) : slinkyDiv x (-1) = -x := by
  have h := slinkyDiv_add_slinkyMod x (b := -1) (by omega)
  simp only [slinkyMod_neg_one, Int.add_zero] at h
  omega

private theorem slinkyDiv_mul_cancel (x : Int) {c : Int} (hc : c ≠ 0) :
    slinkyDiv (x * c) c = x := by
  rw [slinkyDiv_eq_ediv _ hc]
  exact Int.mul_ediv_cancel x hc

private theorem slinkyDiv_mul_of_dvd (x c0 : Int) {c1 : Int} (hc1 : c1 ≠ 0)
    (hd : slinkyMod c0 c1 = 0) :
    slinkyDiv (x * c0) c1 = x * slinkyDiv c0 c1 := by
  have h0 := slinkyDiv_add_slinkyMod c0 hc1
  rw [hd, Int.add_zero] at h0
  have hEq : x * c0 = (x * slinkyDiv c0 c1) * c1 := by
    conv_lhs => rw [← h0]
    rw [Int.mul_comm c1, Int.mul_assoc]
  rw [hEq, slinkyDiv_mul_cancel _ hc1]

private theorem slinkyDiv_slinkyDiv (x : Int) {c0 c1 : Int} (h0 : 0 < c0) (h1 : 0 < c1) :
    slinkyDiv (slinkyDiv x c0) c1 = slinkyDiv x (c0 * c1) := by
  have hne0 : c0 ≠ 0 := by omega
  have hne1 : c1 ≠ 0 := by omega
  have hpos : 0 < c0 * c1 := Int.mul_pos h0 h1
  have hne : c0 * c1 ≠ 0 := by omega
  set q0 := slinkyDiv x c0
  set r0 := slinkyMod x c0
  set q1 := slinkyDiv q0 c1
  set r1 := slinkyMod q0 c1
  set q  := slinkyDiv x (c0 * c1)
  set r  := slinkyMod x (c0 * c1)
  have hx0 : c0 * q0 + r0 = x := slinkyDiv_add_slinkyMod x hne0
  have hq0 : c1 * q1 + r1 = q0 := slinkyDiv_add_slinkyMod q0 hne1
  have hx  : c0 * c1 * q + r = x := slinkyDiv_add_slinkyMod x hne
  have hr0_lo : 0 ≤ r0 := slinkyMod_nonneg x hne0
  have hr0_hi : r0 < c0 := slinkyMod_lt x h0
  have hr1_lo : 0 ≤ r1 := slinkyMod_nonneg q0 hne1
  have hr1_hi : r1 < c1 := slinkyMod_lt q0 h1
  have hr_lo  : 0 ≤ r := slinkyMod_nonneg x hne
  have hr_hi  : r < c0 * c1 := slinkyMod_lt x hpos
  have hcomb : c0 * c1 * q1 + (c0 * r1 + r0) = x := by
    have : c0 * (c1 * q1 + r1) + r0 = x := by rw [hq0]; exact hx0
    rw [Int.mul_add, ← Int.mul_assoc] at this; omega
  have hr1_le : c0 * r1 ≤ c0 * (c1 - 1) := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
  have hr1_nn : 0 ≤ c0 * r1 := Int.mul_nonneg (by omega) hr1_lo
  have hcomb_hi : c0 * r1 + r0 < c0 * c1 := by
    rw [Int.mul_sub, Int.mul_one] at hr1_le; omega
  have hdiff : c0 * c1 * (q1 - q) = r - (c0 * r1 + r0) := by
    rw [Int.mul_sub]; omega
  have hlt1 : q1 - q < 1 := by
    by_contra hge
    have : c0 * c1 * 1 ≤ c0 * c1 * (q1 - q) := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
    omega
  have hgt1 : -1 < q1 - q := by
    by_contra hle
    have : c0 * c1 * (q1 - q) ≤ c0 * c1 * (-1) := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
    omega
  omega

private theorem slinkyDiv_add_mul_right (y x : Int) {c : Int} (hc : 0 < c) :
    slinkyDiv (y + x * c) c = x + slinkyDiv y c := by
  have hne : c ≠ 0 := by omega
  rw [slinkyDiv_eq_ediv _ hne, slinkyDiv_eq_ediv _ hne, Int.add_mul_ediv_right y x hne, Int.add_comm]

private theorem slinkyDiv_mul_add_const_of_dvd (x c0 c1 : Int) {c2 : Int} (hc2 : 0 < c2)
    (hd : slinkyMod c0 c2 = 0) :
    slinkyDiv (x * c0 + c1) c2 = x * slinkyDiv c0 c2 + slinkyDiv c1 c2 := by
  have hne : c2 ≠ 0 := by omega
  have h0 := slinkyDiv_add_slinkyMod c0 hne
  rw [hd, Int.add_zero] at h0
  have hEq : x * c0 + c1 = c1 + (x * slinkyDiv c0 c2) * c2 := by
    conv_lhs => rw [← h0]
    rw [Int.mul_comm c2, Int.mul_assoc, Int.add_comm]
  rw [hEq, slinkyDiv_add_mul_right c1 (x * slinkyDiv c0 c2) hc2]

private theorem slinkyMod_self (x : Int) : slinkyMod x x = 0 := by
  by_cases h : x = 0
  · subst h; simp
  · rw [slinkyMod_eq_emod _ h, Int.emod_self]

private theorem slinkyMod_mul_of_dvd (x c0 : Int) {c1 : Int} (hc1 : c1 ≠ 0)
    (hd : slinkyMod c0 c1 = 0) : slinkyMod (x * c0) c1 = 0 := by
  have h0 := slinkyDiv_add_slinkyMod c0 hc1
  rw [hd, Int.add_zero] at h0
  have hEq : x * c0 = 0 + (x * slinkyDiv c0 c1) * c1 := by
    conv_lhs => rw [← h0]
    rw [Int.mul_comm c1, Int.mul_assoc, Int.zero_add]
  rw [hEq, slinkyMod_add_mul 0 _ hc1, zero_slinkyMod]

private theorem slinkyMod_slinkyMod (x c : Int) : slinkyMod (slinkyMod x c) c = slinkyMod x c := by
  by_cases h : c = 0
  · subst h; simp
  · rw [slinkyMod_eq_emod _ h, slinkyMod_eq_emod _ h, Int.emod_emod]

private theorem slinkyMod_add_of_dvd (x c0 : Int) {c1 : Int} (hc1 : c1 ≠ 0)
    (hd : slinkyMod c0 c1 = 0) : slinkyMod (x + c0) c1 = slinkyMod x c1 := by
  have h0 := slinkyDiv_add_slinkyMod c0 hc1
  rw [hd, Int.add_zero] at h0
  have hEq : x + c0 = x + slinkyDiv c0 c1 * c1 := by
    conv_lhs => rw [← h0]
    rw [Int.mul_comm]
  rw [hEq, slinkyMod_add_mul x _ hc1]

private theorem slinkyMod_nonneg_all (x c : Int) : 0 ≤ slinkyMod x c := by
  by_cases h : c = 0
  · subst h; simp
  · exact slinkyMod_nonneg x h

private theorem slinkyDiv_mul_add_slinkyMod (x : Int) {c : Int} (hc : c ≠ 0) :
    slinkyDiv x c * c + slinkyMod x c = x := by
  rw [Int.mul_comm]; exact slinkyDiv_add_slinkyMod x hc

private theorem slinkyMod_add_slinkyDiv_mul (x : Int) {c : Int} (hc : c ≠ 0) :
    slinkyMod x c + slinkyDiv x c * c = x := by
  rw [Int.add_comm]; exact slinkyDiv_mul_add_slinkyMod x hc

private theorem sub_slinkyDiv_mul (x : Int) {c : Int} (hc : c ≠ 0) :
    x - slinkyDiv x c * c = slinkyMod x c := by
  have h := slinkyDiv_mul_add_slinkyMod x hc; omega

private theorem ofBool_slinkyMod_lt_nonpos (x c0 : Int) {c1 : Int} (h : c1 ≤ 0) :
    ofBool (slinkyMod x c0 < c1) = 0 := by
  have hnn := slinkyMod_nonneg_all x c0
  have : ¬ (slinkyMod x c0 < c1) := by omega
  simp [ofBool, this]

private theorem ofBool_slinkyMod_lt_of_pos (x : Int) {c0 c1 : Int} (h0 : 0 < c0) (h1 : c0 ≤ c1) :
    ofBool (slinkyMod x c0 < c1) = 1 := by
  have hlt := slinkyMod_lt x h0
  have : slinkyMod x c0 < c1 := by omega
  simp [ofBool, this]

private theorem ofBool_nonpos_le_slinkyMod (x y : Int) {c0 : Int} (h : c0 ≤ 0) :
    ofBool (c0 ≤ slinkyMod x y) = 1 := by
  have hnn := slinkyMod_nonneg_all x y
  have : c0 ≤ slinkyMod x y := by omega
  simp [ofBool, this]

private theorem ofBool_eq_zero_eq_ne (x y : Int) :
    ofBool (ofBool (x == y) == 0) = ofBool (x != y) := by
  by_cases h : x = y <;> simp [h, ofBool]

private theorem ofBool_ne_zero_eq_eq (x y : Int) :
    ofBool (ofBool (x != y) == 0) = ofBool (x == y) := by
  by_cases h : x = y <;> simp [h, ofBool]

private theorem ofBool_not_eq (x y : Int) :
    ofBool (!toBool (ofBool (x == y))) = ofBool (x != y) := by
  by_cases h : x = y <;> simp [h, ofBool, toBool]

private theorem ofBool_not_ne (x y : Int) :
    ofBool (!toBool (ofBool (x != y))) = ofBool (x == y) := by
  by_cases h : x = y <;> simp [h, ofBool, toBool]

private theorem ofBool_or_not_self (x : Int) :
    ofBool (toBool x || toBool (ofBool (!toBool x))) = 1 := by
  cases toBool x <;> rfl

private theorem ofBool_not_or_self (x : Int) :
    ofBool (toBool (ofBool (!toBool x)) || toBool x) = 1 := by
  cases toBool x <;> rfl

private theorem ofBool_and_not_self (x : Int) :
    ofBool (toBool x && toBool (ofBool (!toBool x))) = 0 := by
  cases toBool x <;> rfl

private theorem ofBool_not_and_self (x : Int) :
    ofBool (toBool (ofBool (!toBool x)) && toBool x) = 0 := by
  cases toBool x <;> rfl

private theorem ofBool_not_lt (x y : Int) :
    ofBool (!toBool (ofBool (x < y))) = ofBool (y ≤ x) := by
  by_cases h : x < y <;> simp [ofBool, toBool, h]

private theorem ofBool_not_le (x y : Int) :
    ofBool (!toBool (ofBool (x ≤ y))) = ofBool (y < x) := by
  by_cases h : x ≤ y <;> simp [ofBool, toBool, h]

private theorem ofBool_nz_and {c : Int} (h : c ≠ 0) (y : Int) :
    ofBool (toBool y) = ofBool (toBool c && toBool y) := by
  have hc : toBool c = true := by simp [toBool, bne_iff_ne, h]
  simp [hc]

private theorem ofBool_and_nz (x : Int) {c : Int} (h : c ≠ 0) :
    ofBool (toBool x) = ofBool (toBool x && toBool c) := by
  have hc : toBool c = true := by simp [toBool, bne_iff_ne, h]
  simp [hc]

/-! ### Section 2: `isTotalIntExpr` & `evalTotalInt` Preservation for Every Rewrite Rule -/

private theorem tot_binOp {te : TypeEnv} {op : BinOp} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (.binOp op a b) = true := by
  simp only [isTotalIntExpr, ha, hb, Bool.and_self]

private theorem tot_left {te : TypeEnv} {op : BinOp} {a b : Expr}
    (h : isTotalIntExpr te (.binOp op a b) = true) : isTotalIntExpr te a = true :=
  (Bool.and_eq_true .. |>.mp h).1

private theorem tot_right {te : TypeEnv} {op : BinOp} {a b : Expr}
    (h : isTotalIntExpr te (.binOp op a b) = true) : isTotalIntExpr te b = true :=
  (Bool.and_eq_true .. |>.mp h).2

private theorem tot_not {te : TypeEnv} {a : Expr}
    (h : isTotalIntExpr te (.not a) = true) : isTotalIntExpr te a = true := h

private theorem tot_select {te : TypeEnv} {c t f : Expr}
    (hc : isTotalIntExpr te c = true) (ht : isTotalIntExpr te t = true) (hf : isTotalIntExpr te f = true) :
    isTotalIntExpr te (.select c t f) = true := by
  simp only [isTotalIntExpr, hc, ht, hf, Bool.and_self]

private theorem ofBool_congr {p q : Prop} [Decidable p] [Decidable q] (h : p ↔ q) :
    ofBool (decide p) = ofBool (decide q) := by
  by_cases hp : p <;> simp [ofBool, hp, h.mp, mt h.mpr]

private theorem ofBool_beq_congr {a b c d : Int} (h : a = b ↔ c = d) :
    ofBool (a == b) = ofBool (c == d) := by
  by_cases hab : a = b <;> simp [ofBool, hab, h.mp, mt h.mpr]

private theorem ofBool_bne_congr {a b c d : Int} (h : a = b ↔ c = d) :
    ofBool (a != b) = ofBool (c != d) := by
  by_cases hab : a = b <;> simp [ofBool, hab, h.mp, mt h.mpr]

private theorem isTotalIntExpr_mkAddConst {te : TypeEnv} {x : Expr} (hx : isTotalIntExpr te x = true)
    (c : Int) : isTotalIntExpr te (mkAddConst x c) = true := by
  unfold mkAddConst
  split
  · exact hx
  · split
    · rfl
    · split
      · exact tot_left hx
      · exact tot_binOp (tot_left hx) rfl
    · exact tot_binOp hx rfl

private theorem evalTotalInt_mkAddConst (env : Env) (x : Expr) (c : Int) :
    evalTotalInt env (mkAddConst x c) = evalTotalInt env x + c := by
  unfold mkAddConst
  split
  · rename_i hc; simp only [beq_iff_eq] at hc; subst hc; omega
  · split
    · simp [evalTotalInt]
    · split
      · rename_i hz; simp only [beq_iff_eq] at hz
        simp only [evalTotalInt, evalIntBinOp]; omega
      · simp only [evalTotalInt, evalIntBinOp]; omega
    · simp [evalTotalInt, evalIntBinOp]

private theorem isTotalIntExpr_mkMulConst {te : TypeEnv} {x : Expr} (hx : isTotalIntExpr te x = true)
    (c : Int) : isTotalIntExpr te (mkMulConst x c) = true := by
  unfold mkMulConst
  split
  · rfl
  · split
    · exact hx
    · split
      · rfl
      · split
        · rfl
        · split
          · exact tot_left hx
          · exact tot_binOp (tot_left hx) rfl
      · exact tot_binOp hx rfl

private theorem evalTotalInt_mkMulConst (env : Env) (x : Expr) (c : Int) :
    evalTotalInt env (mkMulConst x c) = evalTotalInt env x * c := by
  unfold mkMulConst
  split
  · rename_i h0; simp only [beq_iff_eq] at h0; subst h0; simp [evalTotalInt]
  · split
    · rename_i h1; simp only [beq_iff_eq] at h1; subst h1; simp
    · split
      · simp [evalTotalInt]
      · split
        · rename_i h0; simp only [beq_iff_eq] at h0
          simp only [evalTotalInt, evalIntBinOp, Int.mul_assoc, h0, Int.mul_zero]
        · split
          · rename_i h1; simp only [beq_iff_eq] at h1
            simp only [evalTotalInt, evalIntBinOp, Int.mul_assoc, h1, Int.mul_one]
          · simp only [evalTotalInt, evalIntBinOp, Int.mul_assoc]
      · simp [evalTotalInt, evalIntBinOp]

theorem rewriteAdd_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteAdd a b) = true ∧
    ∀ env, evalTotalInt env (rewriteAdd a b) = evalTotalInt env a + evalTotalInt env b := by
  unfold rewriteAdd
  split
  · exact ⟨rfl, fun _ => rfl⟩
  · exact ⟨ha, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨hb, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨isTotalIntExpr_mkAddConst hb _, fun env => by rw [evalTotalInt_mkAddConst]; simp [evalTotalInt]; omega⟩
  · exact ⟨isTotalIntExpr_mkAddConst (tot_left ha) _, fun env => by rw [evalTotalInt_mkAddConst]; simp [evalTotalInt, evalIntBinOp]; omega⟩
  · exact ⟨isTotalIntExpr_mkAddConst (tot_left ha) _, fun env => by rw [evalTotalInt_mkAddConst]; simp [evalTotalInt, evalIntBinOp]; omega⟩
  · exact ⟨tot_binOp rfl (tot_right ha), fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
  · split
    · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
      exact ⟨tot_left hb, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
      exact ⟨tot_left ha, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
      refine ⟨isTotalIntExpr_mkMulConst (tot_left ha) _, fun env => ?_⟩
      rw [evalTotalInt_mkMulConst]; simp only [evalTotalInt, evalIntBinOp, Int.mul_add]
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hC
      simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq, exprEq_iff] at hC
      rcases hC with ⟨⟨⟨hne, rfl⟩, rfl⟩, rfl⟩
      refine ⟨tot_left (tot_left ha), fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]
      exact (slinkyDiv_mul_add_slinkyMod _ hne).symm
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hC
      simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq, exprEq_iff] at hC
      rcases hC with ⟨⟨⟨hne, rfl⟩, rfl⟩, rfl⟩
      refine ⟨tot_left (tot_left hb), fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]
      exact (slinkyMod_add_slinkyDiv_mul _ hne).symm
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
      refine ⟨isTotalIntExpr_mkMulConst (tot_left ha) _, fun env => ?_⟩
      rw [evalTotalInt_mkMulConst]; simp only [evalTotalInt, evalIntBinOp, Int.mul_add, Int.mul_one]
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
      refine ⟨isTotalIntExpr_mkMulConst ha _, fun env => ?_⟩
      rw [evalTotalInt_mkMulConst]; simp only [evalTotalInt, evalIntBinOp, Int.mul_add, Int.mul_one]; omega
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
      refine ⟨isTotalIntExpr_mkMulConst ha 2, fun env => ?_⟩
      rw [evalTotalInt_mkMulConst]; omega
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteSub_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteSub a b) = true ∧
    ∀ env, evalTotalInt env (rewriteSub a b) = evalTotalInt env a - evalTotalInt env b := by
  unfold rewriteSub
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨ha, fun _ => by simp [evalTotalInt]⟩
    · exact ⟨isTotalIntExpr_mkAddConst ha _, fun env => by rw [evalTotalInt_mkAddConst]; simp [evalTotalInt]; omega⟩
    · exact ⟨tot_right hb, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
    · exact ⟨tot_binOp (tot_right hb) (tot_left hb), fun env => by simp [evalTotalInt, evalIntBinOp]⟩
    · exact ⟨tot_binOp ha (tot_right hb), fun env => by simp [evalTotalInt, evalIntBinOp]⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨tot_right ha, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · split
        · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
          exact ⟨tot_left ha, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
        · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨tot_binOp rfl (tot_right hb), fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · split
        · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
          exact ⟨tot_binOp rfl (tot_left hb), fun env => by simp [evalTotalInt, evalIntBinOp]⟩
        · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨tot_binOp rfl (tot_right ha), fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨tot_right hb, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        refine ⟨isTotalIntExpr_mkMulConst (tot_left ha) _, fun env => ?_⟩
        rw [evalTotalInt_mkMulConst]; simp only [evalTotalInt, evalIntBinOp, Int.mul_sub]
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hC
        simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq, exprEq_iff] at hC
        rcases hC with ⟨⟨hne, rfl⟩, rfl⟩
        refine ⟨tot_binOp ha rfl, fun env => ?_⟩
        simp only [evalTotalInt, evalIntBinOp]
        exact (sub_slinkyDiv_mul _ hne).symm
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteMul_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteMul a b) = true ∧
    ∀ env, evalTotalInt env (rewriteMul a b) = evalTotalInt env a * evalTotalInt env b := by
  unfold rewriteMul
  split
  · exact ⟨rfl, fun _ => rfl⟩
  · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨ha, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨hb, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨isTotalIntExpr_mkMulConst hb _, fun env => by rw [evalTotalInt_mkMulConst]; simp [evalTotalInt, Int.mul_comm]⟩
  · exact ⟨isTotalIntExpr_mkMulConst (tot_left ha) _, fun env => by rw [evalTotalInt_mkMulConst]; simp [evalTotalInt, evalIntBinOp, Int.mul_assoc]⟩
  · refine ⟨isTotalIntExpr_mkAddConst (isTotalIntExpr_mkMulConst (tot_left ha) _) _, fun env => ?_⟩
    rw [evalTotalInt_mkAddConst, evalTotalInt_mkMulConst]
    simp only [evalTotalInt, evalIntBinOp, Int.add_mul]
  · refine ⟨isTotalIntExpr_mkMulConst (tot_right ha) _, fun env => ?_⟩
    rw [evalTotalInt_mkMulConst]
    simp only [evalTotalInt, evalIntBinOp, Int.zero_sub, Int.neg_mul, Int.mul_neg]
  · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteDiv_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteDiv a b) = true ∧
    ∀ env, evalTotalInt env (rewriteDiv a b) = slinkyDiv (evalTotalInt env a) (evalTotalInt env b) := by
  unfold rewriteDiv
  split
  · exact ⟨rfl, fun _ => rfl⟩
  · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨ha, fun _ => by simp [evalTotalInt]⟩
  · exact ⟨tot_binOp rfl ha, fun env => by simp [evalTotalInt, evalIntBinOp, slinkyDiv_neg_one]⟩
  · split
    · rename_i hC; simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hC
      refine ⟨isTotalIntExpr_mkMulConst (tot_left ha) _, fun env => ?_⟩
      rw [evalTotalInt_mkMulConst]
      simp only [evalTotalInt, evalIntBinOp]
      exact (slinkyDiv_mul_of_dvd _ _ (by omega) hC.2).symm
    · split
      · rename_i hC; simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at hC
        rcases hC with ⟨rfl, hne⟩
        exact ⟨tot_left ha, fun env => by simp only [evalTotalInt, evalIntBinOp, slinkyDiv_mul_cancel _ hne]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hC; simp only [Bool.and_eq_true, decide_eq_true_eq] at hC
      exact ⟨tot_binOp (tot_left ha) rfl, fun env => by simp only [evalTotalInt, evalIntBinOp, slinkyDiv_slinkyDiv _ hC.1 hC.2]⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hC; simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hC
      refine ⟨isTotalIntExpr_mkAddConst (isTotalIntExpr_mkMulConst (tot_left (tot_left ha)) _) _, fun env => ?_⟩
      rw [evalTotalInt_mkAddConst, evalTotalInt_mkMulConst]
      simp only [evalTotalInt, evalIntBinOp]
      exact (slinkyDiv_mul_add_const_of_dvd _ _ _ hC.1 hC.2).symm
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hC; simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hC
      rcases hC with ⟨hpos, rfl⟩
      refine ⟨tot_binOp (tot_left (tot_left ha)) (tot_binOp (tot_right ha) rfl), fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]
      rw [Int.add_comm (evalTotalInt env _ * _), slinkyDiv_add_mul_right _ _ hpos]
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · split
    · rename_i hC; simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hC
      rcases hC with ⟨hpos, rfl⟩
      refine ⟨tot_binOp (tot_left (tot_right ha)) (tot_binOp (tot_left ha) rfl), fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]
      rw [slinkyDiv_add_mul_right _ _ hpos]
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
  · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteMod_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteMod a b) = true ∧
    ∀ env, evalTotalInt env (rewriteMod a b) = slinkyMod (evalTotalInt env a) (evalTotalInt env b) := by
  unfold rewriteMod
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨rfl, fun _ => by simp [evalTotalInt, slinkyMod_self]⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt]⟩
    · split
      · rename_i hC; simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at hC
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp, slinkyMod_mul_of_dvd _ _ hC.1 hC.2]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; simp only [beq_iff_eq] at hEq; subst hEq
        exact ⟨ha, fun env => by simp only [evalTotalInt, evalIntBinOp, slinkyMod_slinkyMod]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hC; simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at hC
        exact ⟨tot_binOp (tot_left ha) rfl, fun env => by simp only [evalTotalInt, evalIntBinOp, slinkyMod_add_of_dvd _ _ hC.1 hC.2]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hC; simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at hC
        refine ⟨tot_binOp (tot_right ha) rfl, fun env => ?_⟩
        simp only [evalTotalInt, evalIntBinOp]
        rw [Int.add_comm (_ * _)]
        exact (slinkyMod_add_of_dvd _ _ hC.1 (slinkyMod_mul_of_dvd _ _ hC.1 hC.2)).symm
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hC; simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at hC
        refine ⟨tot_binOp (tot_left ha) rfl, fun env => ?_⟩
        simp only [evalTotalInt, evalIntBinOp]
        exact (slinkyMod_add_of_dvd _ _ hC.1 (slinkyMod_mul_of_dvd _ _ hC.1 hC.2)).symm
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteMin_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteMin a b) = true ∧
    ∀ env, evalTotalInt env (rewriteMin a b) = min (evalTotalInt env a) (evalTotalInt env b) := by
  unfold rewriteMin
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨ha, fun _ => by simp⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨tot_binOp hb rfl, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
    · exact ⟨tot_binOp (tot_left ha) rfl, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
    · split
      · exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        refine ⟨isTotalIntExpr_mkAddConst (tot_left ha) _, fun env => ?_⟩
        rw [evalTotalInt_mkAddConst]; simp [evalTotalInt, evalIntBinOp]
      · split
        · rename_i hC; simp only [beq_iff_eq] at hC; subst hC
          refine ⟨isTotalIntExpr_mkAddConst (tot_binOp (tot_left ha) (tot_left hb)) _, fun env => ?_⟩
          rw [evalTotalInt_mkAddConst]; simp [evalTotalInt, evalIntBinOp]
        · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        split
        · exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
        · exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        split
        · exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
        · exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨ha, fun env => by simp [evalTotalInt]; exact le_abs_self _⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨hb, fun env => by simp [evalTotalInt]; exact le_abs_self _⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteMax_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteMax a b) = true ∧
    ∀ env, evalTotalInt env (rewriteMax a b) = max (evalTotalInt env a) (evalTotalInt env b) := by
  unfold rewriteMax
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨ha, fun _ => by simp⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨tot_binOp hb rfl, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
    · exact ⟨tot_binOp (tot_left ha) rfl, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
    · split
      · exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        refine ⟨isTotalIntExpr_mkAddConst (tot_left ha) _, fun env => ?_⟩
        rw [evalTotalInt_mkAddConst]; simp [evalTotalInt, evalIntBinOp]
      · split
        · rename_i hC; simp only [beq_iff_eq] at hC; subst hC
          refine ⟨isTotalIntExpr_mkAddConst (tot_binOp (tot_left ha) (tot_left hb)) _, fun env => ?_⟩
          rw [evalTotalInt_mkAddConst]; simp [evalTotalInt, evalIntBinOp]
        · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        split
        · exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
        · exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        split
        · exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
        · exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨ha, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨hb, fun env => by simp [evalTotalInt, evalIntBinOp]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨hb, fun env => by simp [evalTotalInt]; exact le_abs_self _⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨ha, fun env => by simp [evalTotalInt]; exact le_abs_self _⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteLt_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteLt a b) = true ∧
    ∀ env, evalTotalInt env (rewriteLt a b) = ofBool (evalTotalInt env a < evalTotalInt env b) := by
  unfold rewriteLt
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨rfl, fun _ => by simp [evalTotalInt, ofBool]⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨tot_binOp (tot_left ha) rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
    · exact ⟨tot_binOp rfl (tot_left hb), fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hLe
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_slinkyMod_lt_nonpos _ _ hLe).symm⟩
      · split
        · rename_i hC; simp only [Bool.and_eq_true, decide_eq_true_eq] at hC
          exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_slinkyMod_lt_of_pos _ hC.1 hC.2).symm⟩
        · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteLe_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteLe a b) = true ∧
    ∀ env, evalTotalInt env (rewriteLe a b) = ofBool (evalTotalInt env a ≤ evalTotalInt env b) := by
  unfold rewriteLe
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨rfl, fun _ => by simp [evalTotalInt, ofBool]⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨tot_binOp (tot_left ha) rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
    · exact ⟨tot_binOp rfl (tot_left hb), fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]; omega⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;> exact ⟨rfl, fun env => by simp [evalTotalInt, evalIntBinOp, ofBool]⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hLe
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_nonpos_le_slinkyMod _ _ hLe).symm⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteEq_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteEq a b) = true ∧
    ∀ env, evalTotalInt env (rewriteEq a b) = ofBool (evalTotalInt env a == evalTotalInt env b) := by
  unfold rewriteEq
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨rfl, fun _ => by simp [evalTotalInt, ofBool]⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨tot_binOp hb rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_beq_congr eq_comm⟩
    · refine ⟨tot_binOp (tot_left ha) rfl, fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]; exact ofBool_beq_congr (by omega)
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_beq_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_beq_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_beq_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · refine ⟨isTotalIntExpr_mkBoolean ha, fun env => ?_⟩
      rw [evalTotalInt_mkBoolean]; simp only [evalTotalInt]; cases toBool (evalTotalInt env _) <;> rfl
    · refine ⟨tot_binOp (tot_left ha) (tot_right ha), fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_eq_zero_eq_ne _ _).symm
    · refine ⟨tot_binOp (tot_left ha) (tot_right ha), fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_ne_zero_eq_eq _ _).symm
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteNe_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteNe a b) = true ∧
    ∀ env, evalTotalInt env (rewriteNe a b) = ofBool (evalTotalInt env a != evalTotalInt env b) := by
  unfold rewriteNe
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨rfl, fun _ => by simp [evalTotalInt, ofBool]⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨tot_binOp hb rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_bne_congr eq_comm⟩
    · refine ⟨tot_binOp (tot_left ha) rfl, fun env => ?_⟩
      simp only [evalTotalInt, evalIntBinOp]; exact ofBool_bne_congr (by omega)
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_bne_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_bne_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt, evalIntBinOp]; exact ofBool_bne_congr (by omega)⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨ha, fun env => by simp only [evalTotalInt, evalIntBinOp]; cases (evalTotalInt env _ == evalTotalInt env _) <;> rfl⟩
    · exact ⟨ha, fun env => by simp only [evalTotalInt, evalIntBinOp]; cases (evalTotalInt env _ != evalTotalInt env _) <;> rfl⟩
    · exact ⟨ha, fun env => by simp only [evalTotalInt, evalIntBinOp]; cases decide (evalTotalInt env _ < evalTotalInt env _) <;> rfl⟩
    · exact ⟨ha, fun env => by simp only [evalTotalInt, evalIntBinOp]; cases decide (evalTotalInt env _ ≤ evalTotalInt env _) <;> rfl⟩
    · exact ⟨ha, fun env => by simp only [evalTotalInt]; cases toBool (evalTotalInt env _) <;> rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteAnd_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteAnd a b) = true ∧
    ∀ env, evalTotalInt env (rewriteAnd a b) = ofBool (toBool (evalTotalInt env a) && toBool (evalTotalInt env b)) := by
  unfold rewriteAnd
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; cases toBool (evalTotalInt env a) <;> rfl⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt, toBool, ofBool]⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt, toBool, ofBool]⟩
    · exact ⟨isTotalIntExpr_mkBoolean hb, fun env => by rw [evalTotalInt_mkBoolean]; exact ofBool_nz_and ‹_› _⟩
    · exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; exact ofBool_and_nz _ ‹_›⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt]; exact (ofBool_and_not_self _).symm⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt]; exact (ofBool_not_and_self _).symm⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;>
          exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by
            rw [evalTotalInt_mkBoolean]; simp only [evalTotalInt, evalIntBinOp, toBool_ofBool]
            cases toBool (evalTotalInt env _) <;> cases toBool (evalTotalInt env _) <;> rfl⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;>
          exact ⟨isTotalIntExpr_mkBoolean hb, fun env => by
            rw [evalTotalInt_mkBoolean]; simp only [evalTotalInt, evalIntBinOp, toBool_ofBool]
            cases toBool (evalTotalInt env _) <;> cases toBool (evalTotalInt env _) <;> rfl⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteOr_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteOr a b) = true ∧
    ∀ env, evalTotalInt env (rewriteOr a b) = ofBool (toBool (evalTotalInt env a) || toBool (evalTotalInt env b)) := by
  unfold rewriteOr
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; cases toBool (evalTotalInt env a) <;> rfl⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨isTotalIntExpr_mkBoolean hb, fun env => by rw [evalTotalInt_mkBoolean]; simp [evalTotalInt, toBool]⟩
    · exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; simp [evalTotalInt, toBool]⟩
    · exact ⟨rfl, fun _ => by simp_all [evalTotalInt, toBool, bne_iff_ne, ofBool]⟩
    · exact ⟨rfl, fun _ => by simp_all [evalTotalInt, toBool, bne_iff_ne, ofBool]⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt]; exact (ofBool_or_not_self _).symm⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
        exact ⟨rfl, fun env => by simp only [evalTotalInt]; exact (ofBool_not_or_self _).symm⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;>
          exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by
            rw [evalTotalInt_mkBoolean]; simp only [evalTotalInt, evalIntBinOp, toBool_ofBool]
            cases toBool (evalTotalInt env _) <;> cases toBool (evalTotalInt env _) <;> rfl⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · split
      · rename_i hOr; simp only [Bool.or_eq_true, exprEq_iff] at hOr
        rcases hOr with rfl | rfl <;>
          exact ⟨isTotalIntExpr_mkBoolean hb, fun env => by
            rw [evalTotalInt_mkBoolean]; simp only [evalTotalInt, evalIntBinOp, toBool_ofBool]
            cases toBool (evalTotalInt env _) <;> cases toBool (evalTotalInt env _) <;> rfl⟩
      · exact ⟨tot_binOp ha hb, fun _ => rfl⟩
    · exact ⟨tot_binOp ha hb, fun _ => rfl⟩

theorem rewriteNot_props {te : TypeEnv} {a : Expr} (ha : isTotalIntExpr te a = true) :
    isTotalIntExpr te (rewriteNot a) = true ∧
    ∀ env, evalTotalInt env (rewriteNot a) = ofBool (!toBool (evalTotalInt env a)) := by
  unfold rewriteNot
  split
  · exact ⟨rfl, fun _ => rfl⟩
  · exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; simp [evalTotalInt]⟩
  · exact ⟨tot_binOp (tot_left ha) (tot_right ha), fun env => by simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_not_eq _ _).symm⟩
  · exact ⟨tot_binOp (tot_left ha) (tot_right ha), fun env => by simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_not_ne _ _).symm⟩
  · exact ⟨tot_binOp (tot_right ha) (tot_left ha), fun env => by simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_not_lt _ _).symm⟩
  · exact ⟨tot_binOp (tot_right ha) (tot_left ha), fun env => by simp only [evalTotalInt, evalIntBinOp]; exact (ofBool_not_le _ _).symm⟩
  · exact ⟨ha, fun _ => rfl⟩

theorem rewriteSelect_props {te : TypeEnv} {c t f : Expr}
    (hc : isTotalIntExpr te c = true) (ht : isTotalIntExpr te t = true) (hf : isTotalIntExpr te f = true) :
    isTotalIntExpr te (rewriteSelect c t f) = true ∧
    ∀ env, evalTotalInt env (rewriteSelect c t f) =
      if toBool (evalTotalInt env c) then evalTotalInt env t else evalTotalInt env f := by
  unfold rewriteSelect
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨ht, fun _ => by simp⟩
  · split
    · split
      · rename_i hNz; exact ⟨ht, fun _ => by simp [evalTotalInt, toBool, hNz]⟩
      · rename_i hZ; exact ⟨hf, fun _ => by simp [evalTotalInt, toBool, hZ]⟩
    · exact ⟨tot_select (tot_not hc) hf ht, fun env => by simp only [evalTotalInt, toBool_ofBool]; cases toBool (evalTotalInt env _) <;> rfl⟩
    · split
      · rename_i hE; simp only [Bool.and_eq_true, exprEq_iff] at hE; rcases hE with ⟨rfl, rfl⟩
        exact ⟨tot_binOp (tot_left hc) (tot_right hc), fun env => by simp [evalTotalInt, evalIntBinOp, toBool_ofBool]; omega⟩
      · split
        · rename_i hE; simp only [Bool.and_eq_true, exprEq_iff] at hE; rcases hE with ⟨rfl, rfl⟩
          exact ⟨tot_binOp (tot_left hc) (tot_right hc), fun env => by simp [evalTotalInt, evalIntBinOp, toBool_ofBool]; omega⟩
        · exact ⟨tot_select hc ht hf, fun _ => rfl⟩
    · split
      · rename_i hE; simp only [Bool.and_eq_true, exprEq_iff] at hE; rcases hE with ⟨rfl, rfl⟩
        exact ⟨tot_binOp (tot_left hc) (tot_right hc), fun env => by simp [evalTotalInt, evalIntBinOp, toBool_ofBool]; omega⟩
      · split
        · rename_i hE; simp only [Bool.and_eq_true, exprEq_iff] at hE; rcases hE with ⟨rfl, rfl⟩
          exact ⟨tot_binOp (tot_left hc) (tot_right hc), fun env => by simp [evalTotalInt, evalIntBinOp, toBool_ofBool]; omega⟩
        · exact ⟨tot_select hc ht hf, fun _ => rfl⟩
    · exact ⟨tot_select hc ht hf, fun _ => rfl⟩

theorem rewriteAbs_props {te : TypeEnv} {a : Expr} (ha : isTotalIntExpr te a = true) :
    isTotalIntExpr te (rewriteAbs a) = true ∧
    ∀ env, evalTotalInt env (rewriteAbs a) = Int.ofNat (evalTotalInt env a).natAbs := by
  unfold rewriteAbs
  split
  · exact ⟨rfl, fun _ => rfl⟩
  · exact ⟨ha, fun env => by simp [evalTotalInt]⟩
  · exact ⟨by simp [isTotalIntExpr, tot_right ha], fun env => by simp [evalTotalInt, evalIntBinOp]⟩
  · exact ⟨by simp [isTotalIntExpr, ha], fun _ => rfl⟩

theorem rewriteAndThen_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteAndThen a b) = true ∧
    ∀ env, evalTotalInt env (rewriteAndThen a b) =
      ofBool (toBool (evalTotalInt env a) && toBool (evalTotalInt env b)) := by
  unfold rewriteAndThen
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; cases toBool (evalTotalInt env a) <;> rfl⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt, toBool, ofBool]⟩
    · exact ⟨rfl, fun _ => by simp [evalTotalInt, toBool, ofBool]⟩
    · exact ⟨isTotalIntExpr_mkBoolean hb, fun env => by rw [evalTotalInt_mkBoolean]; exact ofBool_nz_and ‹_› _⟩
    · exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; exact ofBool_and_nz _ ‹_›⟩
    · exact ⟨by simp [isTotalIntExpr, ha, hb], fun _ => rfl⟩

theorem rewriteOrElse_props {te : TypeEnv} {a b : Expr}
    (ha : isTotalIntExpr te a = true) (hb : isTotalIntExpr te b = true) :
    isTotalIntExpr te (rewriteOrElse a b) = true ∧
    ∀ env, evalTotalInt env (rewriteOrElse a b) =
      ofBool (toBool (evalTotalInt env a) || toBool (evalTotalInt env b)) := by
  unfold rewriteOrElse
  split
  · rename_i hEq; have := (exprEq_iff ..).mp hEq; subst this
    exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; cases toBool (evalTotalInt env a) <;> rfl⟩
  · split
    · exact ⟨rfl, fun _ => rfl⟩
    · exact ⟨isTotalIntExpr_mkBoolean hb, fun env => by rw [evalTotalInt_mkBoolean]; simp [evalTotalInt, toBool]⟩
    · exact ⟨isTotalIntExpr_mkBoolean ha, fun env => by rw [evalTotalInt_mkBoolean]; simp [evalTotalInt, toBool]⟩
    · exact ⟨rfl, fun _ => by simp_all [evalTotalInt, toBool, bne_iff_ne, ofBool]⟩
    · exact ⟨rfl, fun _ => by simp_all [evalTotalInt, toBool, bne_iff_ne, ofBool]⟩
    · exact ⟨by simp [isTotalIntExpr, ha, hb], fun _ => rfl⟩

end Slinky.Builder
