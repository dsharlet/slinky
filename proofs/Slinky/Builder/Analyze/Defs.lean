/-
Stage 2 data structures, box operations, and analyzePipeline implementation.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Expr
public import Slinky.Input.IR
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Sanitize
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve

@[expose] public section

namespace Slinky.Builder

/-! ### `specMaxVarId` Upper-Bound Corollaries -/

theorem foldl_max_ge_init {α : Type} (f : α → Nat) :
    ∀ (l : List α) (init : Nat), init ≤ l.foldl (fun acc x => max acc (f x)) init
  | [], _ => Nat.le_refl _
  | _ :: r, _ => Nat.le_trans (Nat.le_max_left _ _) (foldl_max_ge_init f r _)
theorem foldl_max_mem_le {α : Type} (f : α → Nat) :
    ∀ {l : List α} {init : Nat} {x : α}, x ∈ l → f x ≤ l.foldl (fun acc y => max acc (f y)) init
  | [], _, _, h => nomatch h
  | _ :: r, _, _, h => (List.mem_cons.mp h).elim
      (fun e => e ▸ Nat.le_trans (Nat.le_max_right _ _) (foldl_max_ge_init f r _)) (foldl_max_mem_le f)

section
variable {spec : PipelineSpec}
theorem mem_args_le_specMaxVarId {v : Var} (h : v ∈ spec.args) : v.id ≤ specMaxVarId spec := by
  simp only [specMaxVarId, le_max_iff]; exact .inl (foldl_max_mem_le (·.id) h)
theorem mem_inputs_le_specMaxVarId {v : Var} (h : v ∈ spec.inputs) : v.id ≤ specMaxVarId spec := by
  simp only [specMaxVarId, le_max_iff]; exact .inr (.inl (foldl_max_mem_le (·.id) h))
theorem mem_outputs_le_specMaxVarId {v : Var} (h : v ∈ spec.outputs) : v.id ≤ specMaxVarId spec := by
  simp only [specMaxVarId, le_max_iff]; exact .inr (.inr (.inl (foldl_max_mem_le (·.id) h)))
theorem mem_buffers_le_specMaxVarId {b : BufferExpr} (h : b ∈ spec.buffers) : bufferExprMaxVarId b ≤ specMaxVarId spec := by
  simp only [specMaxVarId, le_max_iff]; exact .inr (.inr (.inr (.inl (foldl_max_mem_le bufferExprMaxVarId h))))
theorem mem_funcs_le_specMaxVarId {f : Func} (h : f ∈ spec.funcs) : funcMaxVarId f ≤ specMaxVarId spec := by
  simp only [specMaxVarId, le_max_iff]; exact .inr (.inr (.inr (.inr (.inl (foldl_max_mem_le funcMaxVarId h)))))
theorem mem_loops_le_specMaxVarId {n : LoopNode} (h : n ∈ spec.loops.loops) : loopNodeMaxVarId n ≤ specMaxVarId spec := by
  simp only [specMaxVarId, loopNestMaxVarId, le_max_iff]; exact .inr (.inr (.inr (.inr (.inr (.inr (.inl (foldl_max_mem_le loopNodeMaxVarId h)))))))
end

theorem bufferExpr_elemSize_mentions_le {b : BufferExpr} {v : Var} (hm : exprMentionsVar v b.elemSize = true) :
    v.id ≤ bufferExprMaxVarId b := by simp only [bufferExprMaxVarId, le_max_iff]; exact .inr (.inl (exprMentionsVar_le_maxVarId v b.elemSize hm))
theorem loopNode_step_mentions_le {n : LoopNode} {v : Var} (hm : exprMentionsVar v n.step = true) :
    v.id ≤ loopNodeMaxVarId n := by simp only [loopNodeMaxVarId, le_max_iff]; exact .inr (.inl (exprMentionsVar_le_maxVarId v n.step hm))
theorem loopNode_maxWorkers_mentions_le {n : LoopNode} {v : Var} (hm : exprMentionsVar v n.maxWorkers = true) :
    v.id ≤ loopNodeMaxVarId n := by simp only [loopNodeMaxVarId, le_max_iff]; exact .inr (.inr (exprMentionsVar_le_maxVarId v n.maxWorkers hm))

theorem boxExpr_mentions_le {box : BoxExpr} {iv : IntervalExpr} (hiv : iv ∈ box) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ boxExprMaxVarId box) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ boxExprMaxVarId box) := by
  have h1 : intervalExprMaxVarId iv ≤ boxExprMaxVarId box := foldl_max_mem_le intervalExprMaxVarId hiv
  exact ⟨fun e he v hv => Nat.le_trans (exprMentionsVar_le_maxVarId v e hv) (by simp only [intervalExprMaxVarId, he, optExprMaxVarId, Nat.max_le] at h1; exact h1.1),
         fun e he v hv => Nat.le_trans (exprMentionsVar_le_maxVarId v e hv) (by simp only [intervalExprMaxVarId, he, optExprMaxVarId, Nat.max_le] at h1; exact h1.2)⟩

theorem optExprList_mentions_le_fold {xs : List (Option Expr)} {v : Var} (hm : exprMentionsVarOptList v xs = true) :
    v.id ≤ xs.foldl (fun acc s? => max acc (optExprMaxVarId s?)) 0 := by
  suffices ∀ init, v.id ≤ xs.foldl (fun acc s? => max acc (optExprMaxVarId s?)) init from this 0
  induction xs with
  | nil => simp [exprMentionsVarOptList] at hm
  | cons s? r ih => intro init; cases s? with
    | none => exact ih hm _
    | some e => exact ((Bool.or_eq_true _ _).mp hm).elim
                  (fun h => Nat.le_trans (exprMentionsVar_le_maxVarId v e h) (Nat.le_trans (Nat.le_max_right _ _) (foldl_max_ge_init optExprMaxVarId r _))) (ih · _)

private theorem funcInput_box_le {f : Func} {inp : FuncInput} {box : BoxExpr} {iv : IntervalExpr}
    (hinp : inp ∈ f.inputs) (hiv : iv ∈ box) (hb : boxExprMaxVarId box ≤ funcInputMaxVarId inp) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) :=
  have hM : boxExprMaxVarId box ≤ funcMaxVarId f := Nat.le_trans hb
    (by simp only [funcMaxVarId, le_max_iff]; exact .inl (foldl_max_mem_le funcInputMaxVarId hinp))
  let ⟨h1, h2⟩ := boxExpr_mentions_le hiv
  ⟨fun e he v hv => Nat.le_trans (h1 e he v hv) hM, fun e he v hv => Nat.le_trans (h2 e he v hv) hM⟩

section
variable {f : Func} {inp : FuncInput}
theorem funcInput_bounds_mentions_le (hinp : inp ∈ f.inputs) {iv : IntervalExpr} (hiv : iv ∈ inp.bounds) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) :=
  funcInput_box_le hinp hiv (by simp only [funcInputMaxVarId, le_max_iff]; exact .inr (.inl (Nat.le_refl _)))
theorem funcInput_inputCrop_mentions_le (hinp : inp ∈ f.inputs) {iv : IntervalExpr} (hiv : iv ∈ inp.inputCrop) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) :=
  funcInput_box_le hinp hiv (by simp only [funcInputMaxVarId, le_max_iff]; exact .inr (.inr (.inl (Nat.le_refl _))))
theorem funcInput_outputCrop_mentions_le (hinp : inp ∈ f.inputs) {iv : IntervalExpr} (hiv : iv ∈ inp.outputCrop) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) :=
  funcInput_box_le hinp hiv (by simp only [funcInputMaxVarId, le_max_iff]; exact .inr (.inr (.inr (.inl (Nat.le_refl _)))))
theorem funcInput_outputSlice_mentions_le (hinp : inp ∈ f.inputs) {v : Var} (hm : exprMentionsVarOptList v inp.outputSlice = true) :
    v.id ≤ funcMaxVarId f :=
  Nat.le_trans (optExprList_mentions_le_fold hm) (Nat.le_trans (show _ ≤ funcInputMaxVarId inp by simp only [funcInputMaxVarId, le_max_iff]; exact .inr (.inr (.inr (.inr (Nat.le_refl _)))))
    (by simp only [funcMaxVarId, le_max_iff]; exact .inl (foldl_max_mem_le funcInputMaxVarId hinp)))
end

theorem func_callScalars_mentions_le {f : Func} {opId : OpId} {scalars : List Expr} {attrs : CallAttrs}
    (hk : f.kind = .call opId scalars attrs) {v : Var} (hm : exprMentionsVarList v scalars = true) :
    v.id ≤ funcMaxVarId f := by
  simp only [funcMaxVarId, hk, le_max_iff]; exact .inr (.inr (exprMentionsVarList_le_maxVarId v scalars hm))

/-! ### Box Operations & Helper Predicates -/

/-- Pad a shorter box to `rank` with empty intervals `[1, 0]` (used for external input demand boxes). -/
def padBoxEmpty (rank : Nat) (b : BoxExpr) : BoxExpr :=
  if b.length < rank then b ++ List.replicate (rank - b.length) emptyIntervalExpr else b.take rank

/-- Insert or replace a `(Var × BoxExpr)` binding in an association list. -/
def setBoxAssoc (m : List (Var × BoxExpr)) (v : Var) (box : BoxExpr) : List (Var × BoxExpr) :=
  match m with
  | [] => [(v, box)]
  | (k, prev) :: rest => if k == v then (k, box) :: rest else (k, prev) :: setBoxAssoc rest v box

/-- Lookup a `BoxExpr` in an association list. -/
def getBoxAssoc (m : List (Var × BoxExpr)) (v : Var) : Option BoxExpr :=
  (m.find? (fun p => p.1 == v)).map Prod.snd

/-- Insert or empty-aware-union a `(Var × BoxExpr)` binding in an association list. -/
def unionBoxAssoc (m : List (Var × BoxExpr)) (v : Var) (box : BoxExpr) : List (Var × BoxExpr) :=
  match m with
  | [] => [(v, box)]
  | (k, prev) :: rest => if k == v then (k, boxUnion prev box) :: rest else (k, prev) :: unionBoxAssoc rest v box

/-- Whether a `DimExpr.foldFactor` on an internal buffer is allowed in Stage 2:
    either default (`none` or `bufFoldFactor sym d`), or a constant positive integer
    validated against the live extent in Stage 3a (`SlideFold`). -/
def isAllowedInternalFold (sym : Var) (d : Nat) (ff : Option Expr) : Bool :=
  isDefaultDimFold sym d ff || match ff with | some (.const k) => k > 0 | _ => false

/-- Check whether an internal buffer's `DimExpr` uses only default bounds and stride,
    and either a default or constant positive `foldFactor`. -/
def isDefaultDimExpr (sym : Var) (d : Nat) (de : DimExpr) : Bool :=
  isDefaultDimBounds sym d de.bounds && isDefaultDimStride sym d de.stride && isAllowedInternalFold sym d de.foldFactor

/-- Check that a sanitizer replacement RHS is unconditionally total whenever external buffer symbols
    are bound to `.buf _` values (i.e., `bufField`, `bufferSizeBytes`, or `validateBuffer`, no `bufferAt`). -/
def isTotalSanReplacement (extSyms : List Var) : Expr → Bool
  | .bufField sym _ => sym ∈ extSyms
  | .intrinsic .bufferSizeBytes [some (.var sym)] => sym ∈ extSyms
  | .intrinsic .validateBuffer [some (.var sym)] => sym ∈ extSyms
  | _ => false

/-- Check that a sanitized expression does not reference any buffer symbol in `bufSyms`. -/
def exprHasNoBufSyms (bufSyms : List Var) (e : Expr) : Bool := !exprUsesVarPred (fun v => v ∈ bufSyms) e
def intervalHasNoBufSyms (bufSyms : List Var) (iv : IntervalExpr) : Bool :=
  (match iv.min with | some e => exprHasNoBufSyms bufSyms e | none => true) &&
  (match iv.max with | some e => exprHasNoBufSyms bufSyms e | none => true)
def boxHasNoBufSyms (bufSyms : List Var) (box : BoxExpr) : Bool := box.all (intervalHasNoBufSyms bufSyms)
def optExprListHasNoBufSyms (bufSyms : List Var) (xs : List (Option Expr)) : Bool := !exprUsesVarPredOptList (fun v => v ∈ bufSyms) xs
def exprListHasNoBufSyms (bufSyms : List Var) (xs : List Expr) : Bool := !exprUsesVarPredList (fun v => v ∈ bufSyms) xs

section
variable {bufSyms : List Var}
theorem exprHasNoBufSyms_imp {e : Expr} (hnb : exprHasNoBufField e = true) (h : exprHasNoBufSyms bufSyms e = true)
    {v : Var} (hm : exprMentionsVar v e = true) : v ∉ bufSyms := fun hmem => by
  have := exprMentionsVar_imp_usesVarPred (p := fun w => w ∈ bufSyms) (by simp [hmem]) e hnb hm; simp [exprHasNoBufSyms, this] at h
theorem optExprListHasNoBufSyms_imp {xs : List (Option Expr)} (hnb : exprHasNoBufFieldOptList xs = true)
    (h : optExprListHasNoBufSyms bufSyms xs = true) {v : Var} (hm : exprMentionsVarOptList v xs = true) : v ∉ bufSyms := fun hmem => by
  have := exprMentionsVarOptList_imp_usesVarPred (p := fun w => w ∈ bufSyms) (by simp [hmem]) xs hnb hm; simp [optExprListHasNoBufSyms, this] at h
theorem exprListHasNoBufSyms_imp {xs : List Expr} (hnb : exprHasNoBufFieldList xs = true)
    (h : exprListHasNoBufSyms bufSyms xs = true) {v : Var} (hm : exprMentionsVarList v xs = true) : v ∉ bufSyms := fun hmem => by
  have := exprMentionsVarList_imp_usesVarPred (p := fun w => w ∈ bufSyms) (by simp [hmem]) xs hnb hm; simp [exprListHasNoBufSyms, this] at h
end

theorem boxUnion_length (a b : BoxExpr) : (boxUnion a b).length = max a.length b.length := by simp [boxUnion]
theorem boxIntersect_length (a b : BoxExpr) : (boxIntersect a b).length = max a.length b.length := by simp [boxIntersect]
theorem padBoxEmpty_length (rank : Nat) (b : BoxExpr) : (padBoxEmpty rank b).length = rank := by unfold padBoxEmpty; split <;> simp <;> omega

private abbrev boxZipWith (f : IntervalExpr → IntervalExpr → IntervalExpr) (a b : BoxExpr) : BoxExpr :=
  (List.range (max a.length b.length)).map fun d =>
    match a[d]?, b[d]? with | some ia, some ib => f ia ib | some ia, none => ia | none, some ib => ib | none, none => IntervalExpr.all

theorem isBoundedInterval_emptyInterval : isBoundedInterval emptyIntervalExpr = true := rfl
theorem isBoundedBox_emptyReplicate (n : Nat) : isBoundedBox (List.replicate n emptyIntervalExpr) = true := by
  simp [isBoundedBox, isBoundedInterval_emptyInterval]
theorem isBoundedInterval_emptyAwareIntervalUnion {a b : IntervalExpr}
    (ha : isBoundedInterval a = true) (hb : isBoundedInterval b = true) :
    isBoundedInterval (emptyAwareIntervalUnion a b) = true := by
  rcases a with ⟨_|_, _|_⟩ <;> first | (simp [isBoundedInterval] at ha; done) | (rcases b with ⟨_|_, _|_⟩ <;> first | (simp [isBoundedInterval] at hb; done) | rfl)
theorem isBoundedInterval_intersect {a b : IntervalExpr}
    (ha : isBoundedInterval a = true) (hb : isBoundedInterval b = true) :
    isBoundedInterval (IntervalExpr.intersect a b) = true := by
  rcases a with ⟨_|_, _|_⟩ <;> first | (simp [isBoundedInterval] at ha; done) | (rcases b with ⟨_|_, _|_⟩ <;> first | (simp [isBoundedInterval] at hb; done) | rfl)

private theorem isBoundedBox_zipWith {a b : BoxExpr} {f : IntervalExpr → IntervalExpr → IntervalExpr}
    (hf : ∀ x y, isBoundedInterval x = true → isBoundedInterval y = true → isBoundedInterval (f x y) = true)
    (ha : isBoundedBox a = true) (hb : isBoundedBox b = true) : isBoundedBox (boxZipWith f a b) = true := by
  simp only [isBoundedBox, List.all_eq_true, List.mem_map, List.mem_range] at ha hb ⊢
  rintro _ ⟨d, hd, rfl⟩; cases h1 : a[d]? <;> cases h2 : b[d]?
  · have := List.getElem?_eq_none_iff.mp h1; have := List.getElem?_eq_none_iff.mp h2; omega
  · exact hb _ (List.mem_of_getElem? h2)
  · exact ha _ (List.mem_of_getElem? h1)
  · exact hf _ _ (ha _ (List.mem_of_getElem? h1)) (hb _ (List.mem_of_getElem? h2))

theorem isBoundedBox_boxUnion {a b : BoxExpr} (ha : isBoundedBox a = true) (hb : isBoundedBox b = true) :
    isBoundedBox (boxUnion a b) = true := isBoundedBox_zipWith (fun _ _ => isBoundedInterval_emptyAwareIntervalUnion) ha hb
theorem isBoundedBox_boxIntersect {a b : BoxExpr} (ha : isBoundedBox a = true) (hb : isBoundedBox b = true) :
    isBoundedBox (boxIntersect a b) = true := isBoundedBox_zipWith (fun _ _ => isBoundedInterval_intersect) ha hb
theorem isBoundedBox_take {box : BoxExpr} (h : isBoundedBox box = true) (k : Nat) :
    isBoundedBox (box.take k) = true :=
  List.all_eq_true.mpr fun iv hiv => List.all_eq_true.mp h iv (List.mem_of_mem_take hiv)

theorem mem_list_set_imp {α : Type} :
    ∀ {l : List α} {d : Nat} {v x : α}, x ∈ l.set d v → x ∈ l ∨ x = v
  | [], _, _, _, h => nomatch h
  | _ :: _, 0, _, _, h => (List.mem_cons.mp h).elim Or.inr (Or.inl ∘ List.mem_cons_of_mem _)
  | _ :: _, _ + 1, _, _, h => (List.mem_cons.mp h).elim (fun e => Or.inl (e ▸ List.mem_cons_self))
      (fun hr => (mem_list_set_imp hr).imp (List.mem_cons_of_mem _) id)

theorem isBoundedBox_set {box : BoxExpr} {d : Nat} {iv : IntervalExpr}
    (hb : isBoundedBox box = true) (hiv : isBoundedInterval iv = true) :
    isBoundedBox (box.set d iv) = true :=
  List.all_eq_true.mpr fun x hx => (mem_list_set_imp hx).elim (List.all_eq_true.mp hb x) (· ▸ hiv)

section
variable {okVar : Var → Prop}
@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem boxSafe_emptyInterval : IntervalSafe okVar emptyIntervalExpr :=
  ⟨fun _ h => by simp [emptyIntervalExpr] at h; subst h; exact exprSafe_const _ 1,
   fun _ h => by simp [emptyIntervalExpr] at h; subst h; exact exprSafe_const _ 0⟩
@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem boxSafe_replicate_empty (n : Nat) : BoxSafe okVar (List.replicate n emptyIntervalExpr) :=
  fun _ hiv => (List.mem_replicate.mp hiv).2 ▸ boxSafe_emptyInterval
@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem boxSafe_padBoxEmpty {rank : Nat} {b : BoxExpr} (hb : BoxSafe okVar b) : BoxSafe okVar (padBoxEmpty rank b) := by
  unfold padBoxEmpty; split
  · exact fun iv hiv => (List.mem_append.mp hiv).elim (hb iv) (boxSafe_replicate_empty _ iv)
  · exact fun iv hiv => hb iv (List.mem_of_mem_take hiv)
@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem boxSafe_take {box : BoxExpr} (hb : BoxSafe okVar box) (k : Nat) : BoxSafe okVar (box.take k) :=
  fun iv hiv => hb iv (List.mem_of_mem_take hiv)
@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem boxSafe_set {box : BoxExpr} {d : Nat} {iv : IntervalExpr}
    (hb : BoxSafe okVar box) (hiv : IntervalSafe okVar iv) : BoxSafe okVar (box.set d iv) :=
  fun x hx => (mem_list_set_imp hx).elim (hb x) (· ▸ hiv)
end

section
variable (m : List (Var × BoxExpr))
@[slinky_frame, grind =]
theorem getBoxAssoc_set_self (v : Var) (box : BoxExpr) : getBoxAssoc (setBoxAssoc m v box) v = some box := by
  induction m with | nil => simp [setBoxAssoc, getBoxAssoc] | cons p r ih => simp only [setBoxAssoc, getBoxAssoc] at ih ⊢; split <;> simp_all
@[slinky_frame, grind =]
theorem getBoxAssoc_set_ne {v w : Var} (box : BoxExpr) (hne : w ≠ v) : getBoxAssoc (setBoxAssoc m v box) w = getBoxAssoc m w := by
  induction m with
  | nil => simp [setBoxAssoc, getBoxAssoc, beq_false_of_ne hne.symm]
  | cons p r ih => simp only [setBoxAssoc, getBoxAssoc, List.find?_cons] at ih ⊢; split <;> grind
@[slinky_frame, grind =]
theorem getBoxAssoc_union_self (v : Var) (box : BoxExpr) :
    getBoxAssoc (unionBoxAssoc m v box) v = match getBoxAssoc m v with | some prev => some (boxUnion prev box) | none => some box := by
  induction m with | nil => simp [unionBoxAssoc, getBoxAssoc] | cons p r ih => simp only [unionBoxAssoc, getBoxAssoc, List.find?_cons] at ih ⊢; split <;> grind
@[slinky_frame, grind =]
theorem getBoxAssoc_union_ne {v w : Var} (box : BoxExpr) (hne : w ≠ v) : getBoxAssoc (unionBoxAssoc m v box) w = getBoxAssoc m w := by
  induction m with
  | nil => simp [unionBoxAssoc, getBoxAssoc, beq_false_of_ne hne.symm]
  | cons p r ih => simp only [unionBoxAssoc, getBoxAssoc, List.find?_cons] at ih ⊢; split <;> grind
end

theorem evalPureBox_emptyReplicate (fnEnv : PureExprEnv) (ρ : Env) (n : Nat) :
    evalPureBox fnEnv ρ (List.replicate n emptyIntervalExpr) = .ok (List.replicate n (some 1, some 0)) :=
  evalPureBox_eq_ok_iff.mpr ⟨by simp, fun _ _ _ h1 h2 => by
    simp only [List.getElem?_replicate] at h1 h2; split at h1 <;> simp_all only [↓reduceIte, Option.some.injEq, reduceCtorEq]
    rcases h1 with rfl; rcases h2 with rfl; exact (evalPureInterval_iff ..).mpr ⟨evalPureInt_const _ _ 1, evalPureInt_const _ _ 0⟩⟩

section
variable {fnEnv : PureExprEnv} {ρ : Env}
theorem evalPureBox_padBoxEmpty {rank : Nat} {b : BoxExpr} {eb : List (Option Int × Option Int)}
    (hev : evalPureBox fnEnv ρ b = .ok eb) :
    evalPureBox fnEnv ρ (padBoxEmpty rank b) =
      .ok (if b.length < rank then eb ++ List.replicate (rank - b.length) (some 1, some 0) else eb.take rank) := by
  obtain ⟨hLen, hGet⟩ := evalPureBox_eq_ok_iff.mp hev
  unfold padBoxEmpty; split
  · refine evalPureBox_eq_ok_iff.mpr ⟨by simp [hLen], fun i iv eiv h1 h2 => ?_⟩
    by_cases hi : i < b.length
    · rw [List.getElem?_append_left hi] at h1; rw [List.getElem?_append_left (hLen ▸ hi)] at h2; exact hGet i iv eiv h1 h2
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at h1
      rw [List.getElem?_append_right (hLen ▸ Nat.le_of_not_lt hi), hLen] at h2
      exact (evalPureBox_eq_ok_iff.mp (evalPureBox_emptyReplicate fnEnv ρ (rank - b.length))).2 _ iv eiv h1 h2
  · refine evalPureBox_eq_ok_iff.mpr ⟨by simp [hLen], fun i iv eiv h1 h2 => ?_⟩
    simp only [List.getElem?_take] at h1 h2; split at h1 <;> simp_all only [↓reduceIte, reduceCtorEq]; exact hGet i iv eiv h1 h2
private theorem evalPureExpr_binOp_inv {op : BinOp} {e1 e2 : Expr} {v : RuntimeVal}
    (hp1 : isPureExpr e1 = true) (hp2 : isPureExpr e2 = true) (h : evalPureExpr fnEnv ρ (.binOp op e1 e2) = .ok v)
    (hop : op = .lt ∨ op = .min ∨ op = .max) :
    ∃ x1 x2 : Int, evalPureInt fnEnv ρ e1 = .ok x1 ∧ evalPureInt fnEnv ρ e2 = .ok x2 ∧ v = .int (evalIntBinOp op x1 x2) := by
  unfold evalPureExpr at h; simp only [evalExpr] at h
  rw [evalExpr_eq_evalPureExpr hp1] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, ⟨⟨v1, _⟩, ⟨_, h1, rfl, rfl⟩, h⟩, rfl⟩
  rw [evalExpr_eq_evalPureExpr hp2] at h; peel_monad at h; rcases h with ⟨⟨v2, _⟩, ⟨_, h2, rfl, rfl⟩, v3, h3, rfl, _⟩
  cases v1 <;> cases v2 <;> try (rcases hop with rfl | rfl | rfl <;> simp [evalBinOp] at h3; done)
  simp only [evalBinOp, Except.ok.injEq] at h3
  exact ⟨_, _, evalPureInt_eq_ok_iff.mpr h1, evalPureInt_eq_ok_iff.mpr h2, h3.symm⟩
theorem evalPureInt_binOp_inv_ex {op : BinOp} {e1 e2 : Expr} {r : Int}
    (hp1 : isPureExpr e1 = true) (hp2 : isPureExpr e2 = true)
    (hr : evalPureInt fnEnv ρ (.binOp op e1 e2) = .ok r) (hop : op = .lt ∨ op = .min ∨ op = .max) :
    ∃ x1 x2 : Int, evalPureInt fnEnv ρ e1 = .ok x1 ∧ evalPureInt fnEnv ρ e2 = .ok x2 ∧ evalBinOp op (.int x1) (.int x2) = .ok (.int r) :=
  let ⟨x1, x2, h1, h2, hv⟩ := evalPureExpr_binOp_inv hp1 hp2 (evalPureInt_eq_ok_iff.mp hr) hop
  ⟨x1, x2, h1, h2, by simp [evalBinOp, RuntimeVal.int.inj hv]⟩
theorem evalPureInt_select_inv_ex {c t f : Expr} {r : Int}
    (hpc : isPureExpr c = true) (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (hr : evalPureInt fnEnv ρ (.select c t f) = .ok r) :
    ∃ vc : RuntimeVal, evalPureExpr fnEnv ρ c = .ok vc ∧
      (if vc.isTruthy then evalPureInt fnEnv ρ t = .ok r else evalPureInt fnEnv ρ f = .ok r) := by
  rw [evalPureInt_eq_ok_iff] at hr; unfold evalPureExpr at hr; simp only [evalExpr] at hr
  rw [evalExpr_eq_evalPureExpr hpc] at hr; peel_monad at hr
  rcases hr with ⟨⟨_, _⟩, ⟨⟨vc, _⟩, ⟨_, hc, rfl, rfl⟩, hbr⟩, rfl⟩; refine ⟨vc, hc, ?_⟩
  by_cases htr : vc.isTruthy = true <;> simp only [htr, ↓reduceIte, Bool.false_eq_true] at hbr ⊢
  · rw [evalExpr_eq_evalPureExpr hpt] at hbr; peel_monad at hbr; rcases hbr with ⟨_, h, rfl, _⟩; exact evalPureInt_eq_ok_iff.mpr h
  · rw [evalExpr_eq_evalPureExpr hpf] at hbr; peel_monad at hbr; rcases hbr with ⟨_, h, rfl, _⟩; exact evalPureInt_eq_ok_iff.mpr h
/-- Converse evaluation lemma for bounded `emptyAwareIntervalUnion`:
    because both `hiA < loA` and `hiB < loB` / `loB, hiB` are evaluated strictly,
    a successful evaluation of `emptyAwareIntervalUnion a b` guarantees both `a` and `b`
    evaluate cleanly and the result equals `optIntervalEmptyAwareUnion`. -/
theorem evalPureInterval_emptyAwareIntervalUnion_inv {a b : IntervalExpr} {u : Option Int × Option Int}
    (haB : isBoundedInterval a = true) (hbB : isBoundedInterval b = true)
    (haSafe : IntervalSafe (fun _ => True) a) (hbSafe : IntervalSafe (fun _ => True) b)
    (hu : evalPureInterval fnEnv ρ (emptyAwareIntervalUnion a b) = .ok u) :
    ∃ (loA hiA loB hiB : Int),
      evalPureInterval fnEnv ρ a = .ok (some loA, some hiA) ∧ evalPureInterval fnEnv ρ b = .ok (some loB, some hiB) ∧
      u = optIntervalEmptyAwareUnion (some loA, some hiA) (some loB, some hiB) := by
  rcases a with ⟨_|la, _|ha⟩ <;> try (simp [isBoundedInterval] at haB; done)
  rcases b with ⟨_|lb, _|hb⟩ <;> try (simp [isBoundedInterval] at hbB; done)
  rcases u with ⟨_|vLo, _|vHi⟩ <;> have ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hu <;>
    try (simp [emptyAwareIntervalUnion, OptEndpointEval] at hLo hHi; done)
  have hpLa := (haSafe.1 la rfl).1; have hpHa := (haSafe.2 ha rfl).1; have hpLb := (hbSafe.1 lb rfl).1; have hpHb := (hbSafe.2 hb rfl).1
  obtain ⟨vcA, hCA, hBLo⟩ := evalPureInt_select_inv_ex (by simp [Expr.lt, isPureExpr, hpHa, hpLa]) hpLb
    (by simp [Expr.lt, Expr.min, isPureExpr, hpHb, hpLb, hpLa]) hLo
  obtain ⟨vcA', hCA', hBHi⟩ := evalPureInt_select_inv_ex (by simp [Expr.lt, isPureExpr, hpHa, hpLa]) hpHb
    (by simp [Expr.lt, Expr.max, isPureExpr, hpHb, hpLb, hpHa]) hHi
  rw [hCA] at hCA'; cases hCA'; obtain ⟨hiA, loA, hEvHiA, hEvLoA, rfl⟩ := evalPureExpr_binOp_inv hpHa hpLa hCA (.inl rfl)
  have hEvalA : evalPureInterval fnEnv ρ ⟨some la, some ha⟩ = .ok (some loA, some hiA) := (evalPureInterval_iff ..).mpr ⟨hEvLoA, hEvHiA⟩
  obtain ⟨loB, hiB, hEvalB⟩ : ∃ loB hiB, evalPureInterval fnEnv ρ ⟨some lb, some hb⟩ = .ok (some loB, some hiB) := by
    by_cases hE : hiA < loA
    · simp only [evalIntBinOp, RuntimeVal.isTruthy, ofBool, hE, decide_true, ↓reduceIte, bne_iff_ne, ne_eq, one_ne_zero, not_false_eq_true] at hBLo hBHi
      exact ⟨vLo, vHi, (evalPureInterval_iff ..).mpr ⟨hBLo, hBHi⟩⟩
    · simp only [evalIntBinOp, RuntimeVal.isTruthy, ofBool, hE, decide_false, ↓reduceIte, bne_self_eq_false, Bool.false_eq_true] at hBLo
      obtain ⟨vcB, hCB, _⟩ := evalPureInt_select_inv_ex (by simp [Expr.lt, isPureExpr, hpHb, hpLb]) hpLa (by simp [Expr.min, isPureExpr, hpLa, hpLb]) hBLo
      obtain ⟨hiB, loB, hEvHiB, hEvLoB, _⟩ := evalPureExpr_binOp_inv hpHb hpLb hCB (.inl rfl)
      exact ⟨loB, hiB, (evalPureInterval_iff ..).mpr ⟨hEvLoB, hEvHiB⟩⟩
  have hEq := evalPureInterval_emptyAwareIntervalUnion haSafe hbSafe hEvalA hEvalB
  rw [hu] at hEq; exact ⟨loA, hiA, loB, hiB, hEvalA, hEvalB, Except.ok.inj hEq⟩
theorem evalPureInterval_intersect_inv {a b : IntervalExpr} {u : Option Int × Option Int}
    (haB : isBoundedInterval a = true) (hbB : isBoundedInterval b = true)
    (haSafe : IntervalSafe (fun _ => True) a) (hbSafe : IntervalSafe (fun _ => True) b)
    (hu : evalPureInterval fnEnv ρ (IntervalExpr.intersect a b) = .ok u) :
    ∃ (loA hiA loB hiB : Int),
      evalPureInterval fnEnv ρ a = .ok (some loA, some hiA) ∧ evalPureInterval fnEnv ρ b = .ok (some loB, some hiB) ∧
      u = optIntervalIntersect (some loA, some hiA) (some loB, some hiB) := by
  rcases a with ⟨_|la, _|ha⟩ <;> try (simp [isBoundedInterval] at haB; done)
  rcases b with ⟨_|lb, _|hb⟩ <;> try (simp [isBoundedInterval] at hbB; done)
  rcases u with ⟨_|vLo, _|vHi⟩ <;> have ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hu <;>
    try (simp [IntervalExpr.intersect, OptEndpointEval] at hLo hHi; done)
  obtain ⟨loA, loB, hEvLoA, hEvLoB, hMax⟩ := evalPureInt_binOp_inv_ex (haSafe.1 la rfl).1 (hbSafe.1 lb rfl).1 hLo (.inr (.inr rfl))
  obtain ⟨hiA, hiB, hEvHiA, hEvHiB, hMin⟩ := evalPureInt_binOp_inv_ex (haSafe.2 ha rfl).1 (hbSafe.2 hb rfl).1 hHi (.inr (.inl rfl))
  simp only [evalBinOp, Except.ok.injEq, RuntimeVal.int.injEq] at hMax hMin
  exact ⟨loA, hiA, loB, hiB, (evalPureInterval_iff ..).mpr ⟨hEvLoA, hEvHiA⟩, (evalPureInterval_iff ..).mpr ⟨hEvLoB, hEvHiB⟩,
    by simp [optIntervalIntersect, ← hMax, ← hMin, evalIntBinOp]⟩
theorem evalPureBox_of_getElem?_ok : ∀ (xs : BoxExpr),
    (∀ (d : Nat) (iv : IntervalExpr), xs[d]? = some iv → ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi) →
    ∃ ys, evalPureBox fnEnv ρ xs = .ok ys
  | [], _ => ⟨[], rfl⟩
  | x :: r, h => let ⟨ox, hox⟩ := h 0 x rfl; let ⟨ys, hys⟩ := evalPureBox_of_getElem?_ok r fun d iv => h (d + 1) iv
    ⟨ox :: ys, by rw [evalPureBox] at hys; simp [evalPureBox, List.mapM_cons, hox, hys, bind, Except.bind, pure, Except.pure]⟩
private theorem evalPureBox_pair_inv {a b : BoxExpr} {eo : List (Option Int × Option Int)}
    {f : IntervalExpr → IntervalExpr → IntervalExpr} {g : Option Int × Option Int → Option Int × Option Int → Option Int × Option Int}
    (hLen : a.length = b.length) (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (hf : ∀ {ia ib u}, isBoundedInterval ia = true → isBoundedInterval ib = true →
      IntervalSafe (fun _ => True) ia → IntervalSafe (fun _ => True) ib → evalPureInterval fnEnv ρ (f ia ib) = .ok u →
      ∃ loA hiA loB hiB, evalPureInterval fnEnv ρ ia = .ok (some loA, some hiA) ∧
        evalPureInterval fnEnv ρ ib = .ok (some loB, some hiB) ∧ u = g (some loA, some hiA) (some loB, some hiB))
    (ho : evalPureBox fnEnv ρ (boxZipWith f a b) = .ok eo) :
    ∃ va vb, evalPureBox fnEnv ρ a = .ok va ∧ evalPureBox fnEnv ρ b = .ok vb ∧
      ∀ (d : Nat) oiA oiB oiO, va[d]? = some oiA → vb[d]? = some oiB → eo[d]? = some oiO → oiO = g oiA oiB := by
  obtain ⟨hLenO, hO⟩ := evalPureBox_eq_ok_iff.mp ho
  have hStep : ∀ d (hd : d < a.length), ∃ loA hiA loB hiB oiO, eo[d]? = some oiO ∧
      evalPureInterval fnEnv ρ a[d] = .ok (some loA, some hiA) ∧
      evalPureInterval fnEnv ρ b[d] = .ok (some loB, some hiB) ∧ oiO = g (some loA, some hiA) (some loB, some hiB) := by
    intro d hd; have hdm : d < max a.length b.length := by omega
    have hget : (boxZipWith f a b)[d]? = some (f a[d] b[d]) := by
      simp [List.getElem?_range hdm, List.getElem?_eq_getElem hd, List.getElem?_eq_getElem (hLen ▸ hd)]
    have hdO : d < eo.length := by simp at hLenO; omega
    obtain ⟨loA, hiA, loB, hiB, hA, hB, hEq⟩ := hf (List.all_eq_true.mp haB _ (List.getElem_mem hd))
      (List.all_eq_true.mp hbB _ (List.getElem_mem (hLen ▸ hd))) (haS _ (List.getElem_mem hd))
      (hbS _ (List.getElem_mem (hLen ▸ hd))) (hO d _ _ hget (List.getElem?_eq_getElem hdO))
    exact ⟨loA, hiA, loB, hiB, eo[d], List.getElem?_eq_getElem hdO, hA, hB, hEq⟩
  obtain ⟨va, hva⟩ := evalPureBox_of_getElem?_ok a fun d _ h => by
    obtain ⟨hd, rfl⟩ := List.getElem?_eq_some_iff.mp h; obtain ⟨_, _, _, _, _, _, hA, _, _⟩ := hStep d hd; exact ⟨_, hA⟩
  obtain ⟨vb, hvb⟩ := evalPureBox_of_getElem?_ok b fun d _ h => by
    obtain ⟨hd, rfl⟩ := List.getElem?_eq_some_iff.mp h; obtain ⟨_, _, _, _, _, _, _, hB, _⟩ := hStep d (hLen.symm ▸ hd); exact ⟨_, hB⟩
  obtain ⟨hLenA, hA'⟩ := evalPureBox_eq_ok_iff.mp hva; obtain ⟨_, hB'⟩ := evalPureBox_eq_ok_iff.mp hvb
  refine ⟨va, vb, hva, hvb, fun d oiA oiB oiO h1 h2 h3 => ?_⟩
  have hd : d < a.length := hLenA ▸ (List.getElem?_eq_some_iff.mp h1).1
  obtain ⟨_, _, _, _, oiO', ho', hEvA, hEvB, hEq⟩ := hStep d hd
  have h1' := hA' d _ _ (List.getElem?_eq_getElem hd) h1; have h2' := hB' d _ _ (List.getElem?_eq_getElem (hLen ▸ hd)) h2
  rw [h3] at ho'; rw [hEvA] at h1'; rw [hEvB] at h2'; cases ho'; cases h1'; cases h2'; exact hEq
theorem evalPureBox_boxUnion_inv {a b : BoxExpr} {eu : List (Option Int × Option Int)}
    (hLen : a.length = b.length) (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (hu : evalPureBox fnEnv ρ (boxUnion a b) = .ok eu) :
    ∃ va vb, evalPureBox fnEnv ρ a = .ok va ∧ evalPureBox fnEnv ρ b = .ok vb ∧
      (∀ c, MathBuf.CoordInOptBox va c → MathBuf.CoordInOptBox eu c) ∧
      (∀ c, MathBuf.CoordInOptBox vb c → MathBuf.CoordInOptBox eu c) := by
  obtain ⟨va, vb, hva, hvb, _⟩ := evalPureBox_pair_inv hLen haB hbB haS hbS evalPureInterval_emptyAwareIntervalUnion_inv hu
  exact ⟨va, vb, hva, hvb, fun c => boxUnion_sound_left (by omega) haS hbS hva hvb hu,
    fun c => boxUnion_sound_right (by omega) haS hbS hva hvb hu⟩
theorem evalPureBox_boxIntersect_inv {a b : BoxExpr} {ei : List (Option Int × Option Int)}
    (hLen : a.length = b.length) (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (hi : evalPureBox fnEnv ρ (boxIntersect a b) = .ok ei) :
    ∃ va vb, evalPureBox fnEnv ρ a = .ok va ∧ evalPureBox fnEnv ρ b = .ok vb ∧
      (∀ c, MathBuf.CoordInOptBox ei c ↔ MathBuf.CoordInOptBox va c ∧ MathBuf.CoordInOptBox vb c) := by
  obtain ⟨va, vb, hva, hvb, hEq⟩ := evalPureBox_pair_inv hLen haB hbB haS hbS evalPureInterval_intersect_inv hi
  have hLenI := (evalPureBox_eq_ok_iff.mp hi).1; have hLenA := (evalPureBox_eq_ok_iff.mp hva).1; have hLenB := (evalPureBox_eq_ok_iff.mp hvb).1
  refine ⟨va, vb, hva, hvb, fun c => ⟨fun hc => ?_, fun ⟨hcA, hcB⟩ => boxIntersect_sound hbS hva hvb hi hcA hcB⟩⟩
  have hC : ∀ (d : Nat) (hd : d < a.length), OptIntervalContains va[d] (c.getD d 0) ∧ OptIntervalContains vb[d] (c.getD d 0) := fun d hd => by
    have hdI : d < ei.length := by simp [boxIntersect] at hLenI; omega
    have hE := hEq d va[d] vb[d] ei[d] (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hdI)
    exact (optIntervalIntersect_contains_iff ..).mp (hE ▸ hc d ei[d].1 ei[d].2 (List.getElem?_eq_getElem hdI))
  exact ⟨fun d _ _ h => by obtain ⟨hd, he⟩ := List.getElem?_eq_some_iff.mp h; have h' := (hC d (by omega)).1; rw [he] at h'; exact h',
         fun d _ _ h => by obtain ⟨hd, he⟩ := List.getElem?_eq_some_iff.mp h; have h' := (hC d (by omega)).2; rw [he] at h'; exact h'⟩
end

theorem optIntervalIntersect_subset_left (a b : Option Int × Option Int) : OptIntervalSubset (optIntervalIntersect a b) a := by
  rcases a with ⟨_|_, _|_⟩ <;> rcases b with ⟨_|_, _|_⟩ <;> simp [optIntervalIntersect, OptIntervalSubset]
theorem optIntervalIntersect_subset_right (a b : Option Int × Option Int) : OptIntervalSubset (optIntervalIntersect a b) b := by
  rcases a with ⟨_|_, _|_⟩ <;> rcases b with ⟨_|_, _|_⟩ <;> simp [optIntervalIntersect, OptIntervalSubset]

theorem boxIntersect_mono_bounded {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr} {targetBox : Box}
    (hbSafe : BoxSafe (fun _ => True) b)
    (hA : ∀ (d : Nat) (ia : IntervalExpr) (tiv : Interval), a[d]? = some ia → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ia = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max))
    (hB : ∀ (d : Nat) (ib : IntervalExpr) (tiv : Interval), b[d]? = some ib → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ib = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max)) :
    ∀ (d : Nat) (ii : IntervalExpr) (tiv : Interval), (boxIntersect a b)[d]? = some ii → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ii = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max) := by
  intro d ii tiv hii htiv
  by_cases hlt : d < max a.length b.length
  · simp only [boxIntersect, List.getElem?_map, List.getElem?_range hlt, Option.map_some, Option.some.injEq] at hii; subst hii
    cases h1 : a[d]? <;> cases h2 : b[d]?
    · have := List.getElem?_eq_none_iff.mp h1; have := List.getElem?_eq_none_iff.mp h2; omega
    · exact hB d _ tiv h2 htiv
    · exact hA d _ tiv h1 htiv
    · obtain ⟨oiA, hevA, _⟩ := hA d _ tiv h1 htiv; obtain ⟨oiB, hevB, hsubB⟩ := hB d _ tiv h2 htiv
      exact ⟨_, evalPureInterval_intersect (hbSafe _ (List.mem_of_getElem? h2)) hevA hevB, optIntervalSubset_trans (optIntervalIntersect_subset_right oiA oiB) hsubB⟩
  · rw [List.getElem?_eq_none (by simp [boxIntersect]; omega)] at hii; simp at hii

/-! ### Stage 2 Data Structures -/

/-- A `FuncInput` whose user expressions have been sanitized against external metadata mutation. -/
structure SanitizedFuncInput where
  orig        : FuncInput
  bounds      : BoxExpr
  inputCrop   : BoxExpr
  outputCrop  : BoxExpr
  outputSlice : List (Option Expr)
  deriving Repr

def SanitizedFuncInput.toFuncInput (s : SanitizedFuncInput) : FuncInput :=
  { buffer := s.orig.buffer, bounds := s.bounds, inputCrop := s.inputCrop, outputCrop := s.outputCrop, outputSlice := s.outputSlice }

/-- A `Func` with sanitized input expressions, sanitized call scalars, hoisted root scalar vars,
    and (for unpadded copies writing to external outputs) exact sanitized cover classification. -/
structure SanitizedFunc where
  orig       : Func
  inputs     : List SanitizedFuncInput
  scalars    : List Expr
  scalarVars : List (Var × Expr)
  extCover?  : Option ExtCopyCoverKind
  deriving Repr

def SanitizedFunc.toFunc (sf : SanitizedFunc) : Func :=
  { sf.orig with inputs := sf.inputs.map SanitizedFuncInput.toFuncInput }

/-- Analyzed bounds & sanitized parameters for a single non-root loop `ref ≥ 1`. -/
structure ScopeAnalysis where
  ref        : LoopRef
  loopVar    : Var
  step       : Expr
  maxWorkers : Expr
  loopBounds : IntervalExpr
  /-- Dense per-buffer symbolic bounds inside `ref` (every buffer in `spec.buffers` has an entry). -/
  bounds     : List (Var × BoxExpr)
  deriving Repr

/-- Per-buffer allocation & clone metadata resolved in Stage 2. -/
structure BufferNode where
  sym            : Var
  expr           : BufferExpr
  elemSize       : Expr
  isInput        : Bool
  isOutput       : Bool
  isConstant     : Bool
  storeAt        : LoopRef
  allocBounds    : BoxExpr
  needsUncropped : Bool
  uncroppedSym   : Option Var
  deriving Repr

/-- Complete Stage 2 output passed directly to Stage 4 (`Emit`). -/
structure AnalyzedPipeline where
  spec           : PipelineSpec
  resolved       : ResolvedSchedule
  sanitizer      : Sanitizer
  sanFuncs       : List SanitizedFunc
  hoistedScalars : List (Var × Expr)
  rootBounds     : List (Var × BoxExpr)
  rootReqBounds  : List (Var × BoxExpr)
  scopes         : List ScopeAnalysis
  nodes          : List BufferNode
  constants      : List BufferExpr
  nextVarId      : Nat

namespace AnalyzedPipeline
def findSanFunc? (ap : AnalyzedPipeline) (fid : FuncId) : Option SanitizedFunc := ap.sanFuncs.find? (fun sf => sf.orig.id == fid)
def findScope? (ap : AnalyzedPipeline) (r : LoopRef) : Option ScopeAnalysis := ap.scopes.find? (fun sa => sa.ref == r)
def findNode? (ap : AnalyzedPipeline) (sym : Var) : Option BufferNode := ap.nodes.find? (fun n => n.sym == sym)
/-- Lookup the symbolic bounds of buffer `sym` at scope `r` (`0` = root). -/
def scopeBoundsAt (ap : AnalyzedPipeline) (r : LoopRef) (sym : Var) : Option BoxExpr :=
  if r == 0 then getBoxAssoc ap.rootBounds sym else (ap.findScope? r).bind (fun sa => getBoxAssoc sa.bounds sym)
end AnalyzedPipeline

/-! ### Stage 2 Computation: Sanitize, Analyze Bounds, Init Buffer Nodes -/

/-- Sanitize a single `FuncInput` under output dim variables `outDims`. -/
def sanitizeFuncInput (san : Sanitizer) (outDims : List Var) (inp : FuncInput) :
    Except BuildError (SanitizedFuncInput × Sanitizer) := do
  let (b', san₁) ← sanitizeBox san outDims inp.bounds
  let (ic', san₂) ← sanitizeBox san₁ [] inp.inputCrop
  let (oc', san₃) ← sanitizeBox san₂ [] inp.outputCrop
  let (os', san₄) ← sanitizeOptExprList san₃ [] inp.outputSlice
  .ok ({ orig := inp, bounds := b', inputCrop := ic', outputCrop := oc', outputSlice := os' }, san₄)

/-- Sanitize a list of `FuncInput`s sequentially. -/
def sanitizeFuncInputs (san : Sanitizer) (outDims : List Var) :
    List FuncInput → Except BuildError (List SanitizedFuncInput × Sanitizer)
  | [] => .ok ([], san)
  | inp :: rest => do
    let (s, san₁) ← sanitizeFuncInput san outDims inp
    let (rs, san₂) ← sanitizeFuncInputs san₁ outDims rest
    .ok (s :: rs, san₂)

/-- Sanitize all expressions of a single `Func` (without allocating hoisted scalar vars yet). -/
def sanitizeFuncRaw (spec : PipelineSpec) (san : Sanitizer) (f : Func) :
    Except BuildError (SanitizedFunc × Sanitizer) := do
  let outDims := (f.outputs.head?.map (·.dims)).getD []
  let (sInps, san₁) ← sanitizeFuncInputs san outDims f.inputs
  match f.kind with
  | .call _ scalars _ =>
    let (sScalars, san₂) ← sanitizeExprList san₁ [] scalars
    .ok ({ orig := f, inputs := sInps, scalars := sScalars, scalarVars := [], extCover? := none }, san₂)
  | .copy _ isPadded =>
    -- Verify sanitized copy point expressions are total arithmetic expressions.
    let copyPtsOk := sInps.all fun sinp => sinp.bounds.all fun iv =>
      match iv.min, iv.max with | some e₁, some e₂ => exprBeq e₁ e₂ && isCopyPointExpr e₁ | _, _ => false
    if !copyPtsOk then .error (.unsupportedFeature "copy func bounds must be pure integer point expressions")
    else
      if isPadded then
        let padSrcRankOk := match sInps with
          | [srcInp, _] => match spec.findBuffer? srcInp.orig.buffer with | some sb => srcInp.bounds.length == sb.dims.length | none => false
          | _ => false
        if !padSrcRankOk then .error (.unsupportedFeature "padded copy source bounds rank must match source buffer rank")
        else .ok ({ orig := f, inputs := sInps, scalars := [], scalarVars := [], extCover? := none }, san₁)
      else
        match f.outputs with
        | [o] =>
          if o.buffer ∈ spec.outputs then
            let extSrcRankOk := sInps.all fun sinp =>
              match spec.findBuffer? sinp.orig.buffer with | some ib => sinp.bounds.length == ib.dims.length | none => false
            if !extSrcRankOk then .error (.unsupportedFeature "external output copy source bounds rank must match source buffer rank")
            else
              match spec.findBuffer? o.buffer with
              | some db =>
                match classifyExtOutputCopy o db.dims.length (sInps.map SanitizedFuncInput.toFuncInput) with
                | some cov => .ok ({ orig := f, inputs := sInps, scalars := [], scalarVars := [], extCover? := some cov }, san₁)
                | none => .error (.unsupportedFeature "unsupported external output copy pattern")
              | none => .error (.invalidGraph "missing external output buffer")
          else .ok ({ orig := f, inputs := sInps, scalars := [], scalarVars := [], extCover? := none }, san₁)
        | _ => .error (.invalidGraph "copy func must have exactly 1 output")

/-- Sanitize a list of `Func`s sequentially. -/
def sanitizeFuncs (spec : PipelineSpec) (san : Sanitizer) : List Func → Except BuildError (List SanitizedFunc × Sanitizer)
  | [] => .ok ([], san)
  | f :: rest => do
    let (sf, san₁) ← sanitizeFuncRaw spec san f
    let (rs, san₂) ← sanitizeFuncs spec san₁ rest
    .ok (sf :: rs, san₂)

/-- Sanitize external output `[bufMin v d, bufMax v d]` boxes. -/
def sanitizeExtOutputBoxes (spec : PipelineSpec) (san : Sanitizer) : List Var → Except BuildError (List (Var × BoxExpr) × Sanitizer)
  | [] => .ok ([], san)
  | v :: rest => do
    let bExpr ← match spec.findBuffer? v with | some b => .ok b | none => .error (.invalidGraph s!"missing external output buffer {v.id}")
    let rawBox : BoxExpr := (List.range bExpr.dims.length).map fun d => IntervalExpr.bounds (.bufMin v d) (.bufMax v d)
    let (sanBox, san₁) ← sanitizeBox san [] rawBox
    let (restBoxes, san₂) ← sanitizeExtOutputBoxes spec san₁ rest
    .ok ((v, sanBox) :: restBoxes, san₂)

/-- Sanitize all `LoopNode` `(step, maxWorkers)` pairs in order `r = 1 .. loops.length`. -/
def sanitizeLoopNodes (san : Sanitizer) : List LoopNode → Except BuildError (List (Expr × Expr) × Sanitizer)
  | [] => .ok ([], san)
  | node :: rest => do
    let (step', san₁) ← sanitizeExpr san [] node.step
    let (mw', san₂) ← sanitizeExpr san₁ [] node.maxWorkers
    let (rest', san₃) ← sanitizeLoopNodes san₂ rest
    .ok ((step', mw') :: rest', san₃)

/-- Validate internal buffers have default dims and sanitize their `elemSize`s. -/
def sanitizeInternalElemSizes (spec : PipelineSpec) (san : Sanitizer) : List BufferExpr → Except BuildError (List (Var × Expr) × Sanitizer)
  | [] => .ok ([], san)
  | b :: rest => do
    if b.sym ∈ spec.inputs || b.sym ∈ spec.outputs then
      let (rest', san₁) ← sanitizeInternalElemSizes spec san rest
      .ok (rest', san₁)
    else
      match b.constant with
      | some cb =>
        if b.dims.length != cb.dims.length then .error (.invalidGraph "constant buffer rank mismatch")
        else let (rest', san₁) ← sanitizeInternalElemSizes spec san rest; .ok (rest', san₁)
      | none =>
        let allDefault := (b.dims.zipIdx).all fun (de, d) => isDefaultDimExpr b.sym d de
        if !allDefault then .error (.unsupportedFeature s!"non-default internal buffer bounds/stride/foldFactor on buffer {b.sym.id}")
        else do
          let (sz', san₁) ← sanitizeExpr san [] b.elemSize
          let (rest', san₂) ← sanitizeInternalElemSizes spec san₁ rest
          .ok ((b.sym, sz') :: rest', san₂)

/-- Allocate fresh root `let` variables hoisting every `.call` func's sanitized scalars. -/
def allocateHoistedScalars (nextId : Nat) : List SanitizedFunc → (List SanitizedFunc × List (Var × Expr) × Nat)
  | [] => ([], [], nextId)
  | sf :: rest =>
    match sf.orig.kind with
    | .call _ _ _ =>
      let svs : List (Var × Expr) := (sf.scalars.zipIdx).map fun (e, k) => (⟨nextId + k⟩, e)
      let nextId₁ := nextId + sf.scalars.length
      let sf' := { sf with scalarVars := svs }
      let (rest', allRest, nextId₂) := allocateHoistedScalars nextId₁ rest
      (sf' :: rest', svs ++ allRest, nextId₂)
    | .copy _ _ =>
      let (rest', allRest, nextId₂) := allocateHoistedScalars nextId rest
      (sf :: rest', allRest, nextId₂)

/-- Initialize constant buffer bounds into `rBounds`. -/
def initConstRootBounds (buffers : List BufferExpr) (init : List (Var × BoxExpr)) : List (Var × BoxExpr) :=
  buffers.foldl (fun acc b => match b.constant with
    | some cb => let cbBox : BoxExpr := cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩; setBoxAssoc acc b.sym cbBox
    | none => acc) init

/-- Finalize root bounds for external inputs, constant buffers, and any unproduced buffers. -/
def finalizeRootBounds (spec : PipelineSpec) (rBounds rReqBounds : List (Var × BoxExpr)) :
    List (Var × BoxExpr) × List (Var × BoxExpr) :=
  spec.buffers.foldl (fun (rb, rq) b =>
    if b.sym ∈ spec.inputs then
      let reqB := (getBoxAssoc rq b.sym).getD (List.replicate b.dims.length emptyIntervalExpr)
      (setBoxAssoc rb b.sym reqB, setBoxAssoc rq b.sym reqB)
    else if b.constant.isSome then
      let reqB := (getBoxAssoc rq b.sym).getD (List.replicate b.dims.length emptyIntervalExpr)
      (rb, setBoxAssoc rq b.sym reqB)
    else
      match getBoxAssoc rb b.sym with
      | some _ => (rb, rq)
      | none => (setBoxAssoc rb b.sym (List.replicate b.dims.length emptyIntervalExpr), rq)) (rBounds, rReqBounds)

/-- Propagate root bounds across a single `FuncId` (finalizing its internal outputs, then
    accumulating required demand on its inputs and padded-copy pad buffer). -/
def rootPropagateFunc (spec : PipelineSpec) (sanFuncs : List SanitizedFunc)
    (state : List (Var × BoxExpr) × List (Var × BoxExpr)) (fid : FuncId) :
    Except BuildError (List (Var × BoxExpr) × List (Var × BoxExpr)) := do
  let (rBounds0, rReq0) := state
  let sf ← match sanFuncs.find? (fun x => x.orig.id == fid) with
    | some sf => .ok sf | none => .error (.invalidGraph s!"missing sanitized func {fid.id}")
  let rBounds ← sf.orig.outputs.foldlM (fun rb o =>
    if o.buffer ∈ spec.outputs then .ok rb
    else do
      let bExpr ← match spec.findBuffer? o.buffer with | some b => .ok b | none => .error (.invalidGraph s!"missing buffer {o.buffer.id}")
      let reqBox := (getBoxAssoc rReq0 o.buffer).getD (List.replicate bExpr.dims.length emptyIntervalExpr)
      if reqBox.length != bExpr.dims.length || !isBoundedBox reqBox then
        .error (.unsupportedFeature s!"unbounded internal buffer {o.buffer.id}")
      else .ok (setBoxAssoc rb o.buffer reqBox)) rBounds0
  let outBoxes ← sf.orig.outputs.mapM fun o =>
    match getBoxAssoc rBounds o.buffer with | some ob => .ok ob | none => .error (.invalidGraph s!"missing root bounds for output {o.buffer.id}")
  let fSan := sf.toFunc
  let isUnpaddedExtCopy := match sf.orig.kind, sf.orig.outputs with | .copy _ false, [o] => o.buffer ∈ spec.outputs | _, _ => false
  let rReq1 ← sf.inputs.foldlM (fun rq sinp => do
    let inBuf ← match spec.findBuffer? sinp.orig.buffer with | some b => .ok b | none => .error (.invalidGraph s!"missing input buffer {sinp.orig.buffer.id}")
    let rawIn := computeInputBounds fSan sinp.toFuncInput outBoxes
    let paddedIn := padBoxEmpty inBuf.dims.length rawIn
    if !(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone then
      if rawIn.length != inBuf.dims.length || !isBoundedBox rawIn then .error (.unsupportedFeature s!"unbounded internal buffer {inBuf.sym.id}")
      else .ok (unionBoxAssoc rq inBuf.sym rawIn)
    else
      if isUnpaddedExtCopy && (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) then
        .error (.unsupportedFeature s!"unbounded external/constant source on external output copy {inBuf.sym.id}")
      else .ok (unionBoxAssoc rq inBuf.sym paddedIn)) rReq0
  -- For padded copies, also demand `outBox.take padBuf.dims.length` on `padInp` (`sf.inputs[1]`).
  let rReq2 ← match sf.orig.kind, sf.inputs, outBoxes with
    | .copy _ true, [_, padInp], [ob] => do
      let padBuf ← match spec.findBuffer? padInp.orig.buffer with | some b => .ok b | none => .error (.invalidGraph s!"missing pad buffer {padInp.orig.buffer.id}")
      let padDemand := ob.take padBuf.dims.length
      if padDemand.length != padBuf.dims.length || !isBoundedBox padDemand then .error (.unsupportedFeature s!"unbounded pad buffer demand {padBuf.sym.id}")
      else .ok (unionBoxAssoc rReq1 padBuf.sym padDemand)
    | _, _, _ => .ok rReq1
  .ok (rBounds, rReq2)

/-- Propagate required bounds at root (`r = 0`) over `sched.order` (consumers first, producers last). -/
def computeRootBounds (spec : PipelineSpec) (sched : ResolvedSchedule)
    (sanFuncs : List SanitizedFunc) (extOutBoxes : List (Var × BoxExpr)) :
    Except BuildError (List (Var × BoxExpr) × List (Var × BoxExpr)) := do
  let initRBounds := initConstRootBounds spec.buffers extOutBoxes
  let (rBounds1, rReq1) ← sched.order.foldlM (rootPropagateFunc spec sanFuncs) (initRBounds, [])
  .ok (finalizeRootBounds spec rBounds1 rReq1)

/-- Propagate loop-local bounds across a single `FuncId` inside loop `r`. -/
def loopPropagateFunc (spec : PipelineSpec) (sanFuncs : List SanitizedFunc)
    (r : LoopRef) (crops : List (Var × Nat)) (parentBounds : List (Var × BoxExpr))
    (state : List (Var × BoxExpr) × List (Var × BoxExpr)) (fid : FuncId) :
    Except BuildError (List (Var × BoxExpr) × List (Var × BoxExpr)) := do
  let (curBounds0, reqInL0) := state
  let sf ← match sanFuncs.find? (fun x => x.orig.id == fid) with
    | some sf => .ok sf | none => .error (.invalidGraph s!"missing sanitized func {fid.id}")
  let curBounds ← sf.orig.outputs.foldlM (fun cb o =>
    let isTiledHere := crops.any (fun p => p.1 == o.buffer)
    if (o.buffer ∈ spec.outputs) || isTiledHere then .ok cb
    else do
      let bExpr ← match spec.findBuffer? o.buffer with | some b => .ok b | none => .error (.invalidGraph s!"missing buffer {o.buffer.id}")
      let pb ← match getBoxAssoc parentBounds o.buffer with | some b => .ok b | none => .error (.invalidGraph s!"missing parent bounds for internal buffer {o.buffer.id}")
      let reqBox := match getBoxAssoc reqInL0 o.buffer with | some rb => boxIntersect rb pb | none => List.replicate bExpr.dims.length emptyIntervalExpr
      if reqBox.length != bExpr.dims.length || !isBoundedBox reqBox then
        .error (.unsupportedFeature s!"unbounded internal buffer {o.buffer.id} inside loop {r}")
      else .ok (setBoxAssoc cb o.buffer reqBox)) curBounds0
  let outBoxes ← sf.orig.outputs.mapM fun o =>
    match getBoxAssoc curBounds o.buffer with | some ob => .ok ob | none => .error (.invalidGraph s!"missing loop bounds for output {o.buffer.id}")
  let fSan := sf.toFunc
  let reqInL1 ← sf.inputs.foldlM (fun rq sinp => do
    let inBuf ← match spec.findBuffer? sinp.orig.buffer with | some b => .ok b | none => .error (.invalidGraph s!"missing input buffer {sinp.orig.buffer.id}")
    if !(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone then
      let rawIn := computeInputBounds fSan sinp.toFuncInput outBoxes
      if rawIn.length != inBuf.dims.length || !isBoundedBox rawIn then
        .error (.unsupportedFeature s!"unbounded internal buffer {inBuf.sym.id} inside loop {r}")
      else .ok (unionBoxAssoc rq inBuf.sym rawIn)
    else .ok rq) reqInL0
  let reqInL2 ← match sf.orig.kind, sf.inputs, outBoxes with
    | .copy _ true, [_, padInp], [ob] => do
      let padBuf ← match spec.findBuffer? padInp.orig.buffer with | some b => .ok b | none => .error (.invalidGraph s!"missing pad buffer {padInp.orig.buffer.id}")
      if !(padBuf.sym ∈ spec.inputs) && padBuf.constant.isNone then
        let padDemand := ob.take padBuf.dims.length
        if padDemand.length != padBuf.dims.length || !isBoundedBox padDemand then
          .error (.unsupportedFeature s!"unbounded pad buffer demand {padBuf.sym.id} inside loop {r}")
        else .ok (unionBoxAssoc reqInL1 padBuf.sym padDemand)
      else .ok reqInL1
    | _, _, _ => .ok reqInL1
  .ok (curBounds, reqInL2)

/-- Analyze a single non-root loop `r` given already-analyzed parent-scope bounds `parentBounds`. -/
def analyzeOneLoop (spec : PipelineSpec) (sched : ResolvedSchedule)
    (sanFuncs : List SanitizedFunc) (r : LoopRef) (step mw : Expr)
    (parentBounds : List (Var × BoxExpr)) : Except BuildError ScopeAnalysis := do
  let crops := sched.loopCrops r
  let lv := sched.loopVar r
  -- 1. Compute `loopBounds` as empty-aware union of parent bounds across `loopCrops r`.
  let lBounds? ← crops.foldlM (fun acc? (buf, dim) => do
    let pb ← match getBoxAssoc parentBounds buf with | some b => .ok b | none => .error (.invalidGraph s!"missing parent bounds for tiled buffer {buf.id}")
    let piv ← match pb[dim]? with | some iv => .ok iv | none => .error (.invalidSchedule s!"tiled dim {dim} out of range for buffer {buf.id}")
    if !isBoundedInterval piv then .error (.unsupportedFeature s!"unbounded loop dimension on buffer {buf.id}")
    else .ok (match acc? with | none => some piv | some acc => some (emptyAwareIntervalUnion acc piv))) none
  let loopBounds ← match lBounds? with | some lb => .ok lb | none => .error (.invalidSchedule "empty loopCrops for non-root loop")
  -- 2. Tile interval `[lv, lv + step - 1]`.
  let tile : IntervalExpr := ⟨some (.var lv), some (.sub (.add (.var lv) step) (.const 1))⟩
  -- 3. Initialize `curBounds` from `parentBounds` and intersect `loopCrops r` dims with `tile`.
  let curBounds0 ← crops.foldlM (fun cb (buf, dim) => do
    let pb ← match getBoxAssoc cb buf with | some b => .ok b | none => .error (.invalidGraph s!"missing parent bounds for tiled buffer {buf.id}")
    let piv ← match pb[dim]? with | some iv => .ok iv | none => .error (.invalidSchedule s!"tiled dim {dim} out of range for buffer {buf.id}")
    let croppedIv := IntervalExpr.intersect piv tile
    .ok (setBoxAssoc cb buf (pb.set dim croppedIv))) parentBounds
  -- 4. Propagate bounds over `sched.loopFuncs r` (consumers first, producers last).
  let (curBounds, _) ← (sched.loopFuncs r).foldlM (loopPropagateFunc spec sanFuncs r crops parentBounds) (curBounds0, [])
  .ok { ref := r, loopVar := lv, step := step, maxWorkers := mw, loopBounds := loopBounds, bounds := curBounds }

/-- Analyze all non-root loops `r = 1 .. loops.length` in parent-before-child order
    (guaranteed by `TreeWellFormed`: `parentOf r < r`). -/
def analyzeAllLoops (spec : PipelineSpec) (sched : ResolvedSchedule)
    (sanFuncs : List SanitizedFunc) (rootBounds : List (Var × BoxExpr))
    (sanLoops : List (Expr × Expr)) : Except BuildError (List ScopeAnalysis) :=
  (sanLoops.zipIdx).foldlM (fun scopes ((step, mw), i) => do
    let r : LoopRef := i + 1
    let par := spec.loops.parentOf r
    let parBounds ←
      if par == 0 then .ok rootBounds
      else match scopes.find? (fun sa => sa.ref == par) with
        | some sa => .ok sa.bounds | none => .error (.invalidSchedule s!"parent loop {par} not analyzed before child {r}")
    let sa ← analyzeOneLoop spec sched sanFuncs r step mw parBounds
    .ok (scopes ++ [sa])) []

/-- Structural recursion building `BufferNode` metadata for `buffers`, allocating fresh
    `uncroppedSym` clones for internal buffers produced strictly below their `storeAt`. -/
def buildBufferNodesAux (spec : PipelineSpec) (sched : ResolvedSchedule)
    (rootBounds : List (Var × BoxExpr)) (scopes : List ScopeAnalysis)
    (elemSizes : List (Var × Expr)) (nextId : Nat) :
    List BufferExpr → Except BuildError (List BufferNode × Nat)
  | [] => .ok ([], nextId)
  | b :: rest => do
    let isIn := b.sym ∈ spec.inputs
    let isOut := b.sym ∈ spec.outputs
    let isConst := b.constant.isSome
    let sAt := sched.storeAt b.sym
    let allocB ←
      if sAt == 0 then
        match getBoxAssoc rootBounds b.sym with | some rb => .ok rb | none => .error (.invalidGraph s!"missing root bounds for buffer {b.sym.id}")
      else
        match (scopes.find? (fun sa => sa.ref == sAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym) with
        | some sb => .ok sb | none => .error (.invalidGraph s!"missing scope bounds for buffer {b.sym.id} at {sAt}")
    let elemSz : Expr := match b.constant with
      | some cb => .const cb.elemSize
      | none => match elemSizes.find? (fun p => p.1 == b.sym) with | some (_, e) => e | none => b.elemSize
    let needsUnc :=
      if isIn || isOut || isConst then false
      else match spec.findProducer? b.sym with | some f => sched.computeAt f.id != sAt | none => false
    let (uncSym?, nextId') := if needsUnc then (some ⟨nextId⟩, nextId + 1) else (none, nextId)
    let node : BufferNode := {
      sym := b.sym, expr := b, elemSize := elemSz, isInput := isIn, isOutput := isOut,
      isConstant := isConst, storeAt := sAt, allocBounds := allocB, needsUncropped := needsUnc, uncroppedSym := uncSym?
    }
    let (restNodes, finalId) ← buildBufferNodesAux spec sched rootBounds scopes elemSizes nextId' rest
    .ok (node :: restNodes, finalId)

def buildBufferNodes (spec : PipelineSpec) (sched : ResolvedSchedule)
    (rootBounds : List (Var × BoxExpr)) (scopes : List ScopeAnalysis)
    (elemSizes : List (Var × Expr)) (startVarId : Nat) : Except BuildError (List BufferNode × Nat) :=
  buildBufferNodesAux spec sched rootBounds scopes elemSizes startVarId spec.buffers

/-- Full Stage 2 entry point: sanitize all user expressions, propagate bounds across all scopes,
    and build buffer nodes. -/
def analyzePipeline (spec : PipelineSpec) (sched : ResolvedSchedule) : Except BuildError AnalyzedPipeline := do
  let extSyms := spec.inputs ++ spec.outputs
  let bufSyms := spec.buffers.map (·.sym)
  let san0 := Sanitizer.init extSyms sched.nextVarId
  -- 1. Sanitize external output initial bounds.
  let (extOutBoxes, san1) ← sanitizeExtOutputBoxes spec san0 spec.outputs
  -- 2. Sanitize all funcs.
  let (rawSanFuncs, sanCur) ← sanitizeFuncs spec san1 spec.funcs
  -- 3. Sanitize all loop nodes.
  let (sanLoops, san2) ← sanitizeLoopNodes sanCur spec.loops.loops
  -- 4. Validate internal default dims and sanitize internal `elemSize`s.
  let (intElemSizes, san3) ← sanitizeInternalElemSizes spec san2 spec.buffers
  -- 5. Check all sanitizer replacements are unconditionally total (no `bufferAt`)
  --    and no sanitized user expression references any buffer symbol as a scalar variable.
  if !san3.replacements.all (fun (_, rhs) => isTotalSanReplacement extSyms rhs) then
    .error (.unsupportedFeature "buffer_at in user expression is not supported in Layer 2")
  else
    let noBufOk :=
      rawSanFuncs.all (fun sf =>
        sf.inputs.all (fun sinp =>
          boxHasNoBufSyms bufSyms sinp.bounds && boxHasNoBufSyms bufSyms sinp.inputCrop &&
          boxHasNoBufSyms bufSyms sinp.outputCrop && optExprListHasNoBufSyms bufSyms sinp.outputSlice) &&
        exprListHasNoBufSyms bufSyms sf.scalars) &&
      sanLoops.all (fun (st, mw) => exprHasNoBufSyms bufSyms st && exprHasNoBufSyms bufSyms mw) &&
      intElemSizes.all (fun (_, sz) => exprHasNoBufSyms bufSyms sz)
    if !noBufOk then .error (.invalidGraph "buffer symbol referenced as scalar variable in user expression")
    else do
      -- 6. Allocate hoisted scalar vars strictly above `san3.nextVarId`.
      let (sanFuncs, hoistedScalars, nextId1) := allocateHoistedScalars san3.nextVarId rawSanFuncs
      -- 7. Top-down bounds analysis at root and all loops.
      let (rootBounds, rootReqBounds) ← computeRootBounds spec sched sanFuncs extOutBoxes
      let scopes ← analyzeAllLoops spec sched sanFuncs rootBounds sanLoops
      -- 8. Initialize buffer nodes (allocating `.uncropped` vars above `nextId1`).
      let (nodes, nextId2) ← buildBufferNodes spec sched rootBounds scopes intElemSizes nextId1
      let constants := spec.buffers.filter (fun b => b.constant.isSome)
      .ok {
        spec := spec, resolved := sched, sanitizer := san3, sanFuncs := sanFuncs,
        hoistedScalars := hoistedScalars, rootBounds := rootBounds, rootReqBounds := rootReqBounds,
        scopes := scopes, nodes := nodes, constants := constants, nextVarId := nextId2
      }

end Slinky.Builder
