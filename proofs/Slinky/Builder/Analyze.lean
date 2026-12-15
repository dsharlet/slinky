/-
Stage 2 of verified DAG-based `build_pipeline`: user-expression sanitization,
top-down symbolic scope bounds analysis, buffer-node initialization, and
soundness/monotonicity theorems.

Mirrors `sanitize_user_exprs`, `analyze_root_bounds`, `analyze_loop`,
`init_buffer_nodes`, and `needs_uncropped` in `slinky/builder/pipeline.cc`.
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
  | a :: rest, init =>
    Nat.le_trans (Nat.le_max_left init (f a)) (foldl_max_ge_init f rest (max init (f a)))

theorem foldl_max_mem_le {α : Type} (f : α → Nat) :
    ∀ {l : List α} {init : Nat} {x : α}, x ∈ l → f x ≤ l.foldl (fun acc y => max acc (f y)) init
  | [], _, _, h => by simp at h
  | a :: rest, init, x, h => by
    simp only [List.mem_cons] at h
    simp only [List.foldl_cons]
    rcases h with rfl | hr
    · exact Nat.le_trans (Nat.le_max_right init (f x)) (foldl_max_ge_init f rest _)
    · exact foldl_max_mem_le f hr

theorem mem_args_le_specMaxVarId {spec : PipelineSpec} {v : Var} (h : v ∈ spec.args) :
    v.id ≤ specMaxVarId spec := by
  unfold specMaxVarId
  exact Nat.le_trans (foldl_max_mem_le (·.id) h) (Nat.le_max_left _ _)

theorem mem_inputs_le_specMaxVarId {spec : PipelineSpec} {v : Var} (h : v ∈ spec.inputs) :
    v.id ≤ specMaxVarId spec := by
  unfold specMaxVarId
  exact Nat.le_trans (foldl_max_mem_le (·.id) h)
    (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))

theorem mem_outputs_le_specMaxVarId {spec : PipelineSpec} {v : Var} (h : v ∈ spec.outputs) :
    v.id ≤ specMaxVarId spec := by
  unfold specMaxVarId
  exact Nat.le_trans (foldl_max_mem_le (·.id) h)
    (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))

theorem mem_buffers_le_specMaxVarId {spec : PipelineSpec} {b : BufferExpr} (h : b ∈ spec.buffers) :
    bufferExprMaxVarId b ≤ specMaxVarId spec := by
  unfold specMaxVarId
  exact Nat.le_trans (foldl_max_mem_le bufferExprMaxVarId h)
    (Nat.le_trans (Nat.le_max_left _ _)
      (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))))

theorem mem_funcs_le_specMaxVarId {spec : PipelineSpec} {f : Func} (h : f ∈ spec.funcs) :
    funcMaxVarId f ≤ specMaxVarId spec := by
  unfold specMaxVarId
  exact Nat.le_trans (foldl_max_mem_le funcMaxVarId h)
    (Nat.le_trans (Nat.le_max_left _ _)
      (Nat.le_trans (Nat.le_max_right _ _)
        (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))))

theorem mem_loops_le_specMaxVarId {spec : PipelineSpec} {n : LoopNode} (h : n ∈ spec.loops.loops) :
    loopNodeMaxVarId n ≤ specMaxVarId spec := by
  have h1 : loopNodeMaxVarId n ≤ loopNestMaxVarId spec.loops := by
    unfold loopNestMaxVarId
    exact Nat.le_trans (foldl_max_mem_le loopNodeMaxVarId h) (Nat.le_max_left _ _)
  unfold specMaxVarId
  exact Nat.le_trans h1
    (Nat.le_trans (Nat.le_max_right _ _)
      (Nat.le_trans (Nat.le_max_right _ _)
        (Nat.le_trans (Nat.le_max_right _ _)
          (Nat.le_trans (Nat.le_max_right _ _)
            (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))))))

theorem bufferExpr_elemSize_mentions_le {b : BufferExpr} {v : Var}
    (hm : exprMentionsVar v b.elemSize = true) :
    v.id ≤ bufferExprMaxVarId b := by
  unfold bufferExprMaxVarId
  exact Nat.le_trans (exprMentionsVar_le_maxVarId v b.elemSize hm)
    (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))

theorem loopNode_step_mentions_le {n : LoopNode} {v : Var}
    (hm : exprMentionsVar v n.step = true) :
    v.id ≤ loopNodeMaxVarId n := by
  unfold loopNodeMaxVarId
  exact Nat.le_trans (exprMentionsVar_le_maxVarId v n.step hm)
    (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))

theorem loopNode_maxWorkers_mentions_le {n : LoopNode} {v : Var}
    (hm : exprMentionsVar v n.maxWorkers = true) :
    v.id ≤ loopNodeMaxVarId n := by
  unfold loopNodeMaxVarId
  exact Nat.le_trans (exprMentionsVar_le_maxVarId v n.maxWorkers hm)
    (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))

theorem boxExpr_mentions_le {box : BoxExpr} {iv : IntervalExpr} (hiv : iv ∈ box) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ boxExprMaxVarId box) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ boxExprMaxVarId box) := by
  have h1 : intervalExprMaxVarId iv ≤ boxExprMaxVarId box :=
    foldl_max_mem_le intervalExprMaxVarId hiv
  constructor
  · intro e he v hv
    have hle := exprMentionsVar_le_maxVarId v e hv
    unfold intervalExprMaxVarId optExprMaxVarId at h1
    rw [he] at h1
    exact Nat.le_trans hle (Nat.le_trans (Nat.le_max_left _ _) h1)
  · intro e he v hv
    have hle := exprMentionsVar_le_maxVarId v e hv
    unfold intervalExprMaxVarId optExprMaxVarId at h1
    rw [he] at h1
    exact Nat.le_trans hle (Nat.le_trans (Nat.le_max_right _ _) h1)

theorem optExprList_mentions_le_fold {xs : List (Option Expr)} {v : Var}
    (hm : exprMentionsVarOptList v xs = true) :
    v.id ≤ xs.foldl (fun acc s? => max acc (optExprMaxVarId s?)) 0 := by
  suffices ∀ init, v.id ≤ xs.foldl (fun acc s? => max acc (optExprMaxVarId s?)) init from this 0
  induction xs with
  | nil => simp [exprMentionsVarOptList] at hm
  | cons s? rest ih =>
    intro init
    cases s? with
    | none =>
      simp only [exprMentionsVarOptList] at hm
      simp only [List.foldl_cons, optExprMaxVarId]
      exact ih hm _
    | some e =>
      simp only [exprMentionsVarOptList, Bool.or_eq_true] at hm
      simp only [List.foldl_cons, optExprMaxVarId]
      rcases hm with he | hr
      · exact Nat.le_trans (exprMentionsVar_le_maxVarId v e he)
          (Nat.le_trans (Nat.le_max_right _ _) (foldl_max_ge_init optExprMaxVarId rest _))
      · exact ih hr _

theorem funcInput_bounds_mentions_le {f : Func} {inp : FuncInput} (hinp : inp ∈ f.inputs)
    {iv : IntervalExpr} (hiv : iv ∈ inp.bounds) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) := by
  have hfi : funcInputMaxVarId inp ≤ funcMaxVarId f := by
    unfold funcMaxVarId
    exact Nat.le_trans (foldl_max_mem_le funcInputMaxVarId hinp) (Nat.le_max_left _ _)
  have hb : boxExprMaxVarId inp.bounds ≤ funcInputMaxVarId inp := by
    unfold funcInputMaxVarId
    exact Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
  obtain ⟨h1, h2⟩ := boxExpr_mentions_le hiv
  exact ⟨fun e he v hv => Nat.le_trans (h1 e he v hv) (Nat.le_trans hb hfi),
         fun e he v hv => Nat.le_trans (h2 e he v hv) (Nat.le_trans hb hfi)⟩

theorem funcInput_inputCrop_mentions_le {f : Func} {inp : FuncInput} (hinp : inp ∈ f.inputs)
    {iv : IntervalExpr} (hiv : iv ∈ inp.inputCrop) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) := by
  have hfi : funcInputMaxVarId inp ≤ funcMaxVarId f := by
    unfold funcMaxVarId
    exact Nat.le_trans (foldl_max_mem_le funcInputMaxVarId hinp) (Nat.le_max_left _ _)
  have hb : boxExprMaxVarId inp.inputCrop ≤ funcInputMaxVarId inp := by
    unfold funcInputMaxVarId
    exact Nat.le_trans (Nat.le_max_left _ _) (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
  obtain ⟨h1, h2⟩ := boxExpr_mentions_le hiv
  exact ⟨fun e he v hv => Nat.le_trans (h1 e he v hv) (Nat.le_trans hb hfi),
         fun e he v hv => Nat.le_trans (h2 e he v hv) (Nat.le_trans hb hfi)⟩

theorem funcInput_outputCrop_mentions_le {f : Func} {inp : FuncInput} (hinp : inp ∈ f.inputs)
    {iv : IntervalExpr} (hiv : iv ∈ inp.outputCrop) :
    (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) ∧
    (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id ≤ funcMaxVarId f) := by
  have hfi : funcInputMaxVarId inp ≤ funcMaxVarId f := by
    unfold funcMaxVarId
    exact Nat.le_trans (foldl_max_mem_le funcInputMaxVarId hinp) (Nat.le_max_left _ _)
  have hb : boxExprMaxVarId inp.outputCrop ≤ funcInputMaxVarId inp := by
    unfold funcInputMaxVarId
    exact Nat.le_trans (Nat.le_max_left _ _)
      (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))
  obtain ⟨h1, h2⟩ := boxExpr_mentions_le hiv
  exact ⟨fun e he v hv => Nat.le_trans (h1 e he v hv) (Nat.le_trans hb hfi),
         fun e he v hv => Nat.le_trans (h2 e he v hv) (Nat.le_trans hb hfi)⟩

theorem funcInput_outputSlice_mentions_le {f : Func} {inp : FuncInput} (hinp : inp ∈ f.inputs)
    {v : Var} (hm : exprMentionsVarOptList v inp.outputSlice = true) :
    v.id ≤ funcMaxVarId f := by
  have hfi : funcInputMaxVarId inp ≤ funcMaxVarId f := by
    unfold funcMaxVarId
    exact Nat.le_trans (foldl_max_mem_le funcInputMaxVarId hinp) (Nat.le_max_left _ _)
  have hs : inp.outputSlice.foldl (fun acc s? => max acc (optExprMaxVarId s?)) 0 ≤ funcInputMaxVarId inp := by
    unfold funcInputMaxVarId
    exact Nat.le_trans (Nat.le_max_right _ _)
      (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))
  exact Nat.le_trans (optExprList_mentions_le_fold hm) (Nat.le_trans hs hfi)

theorem func_callScalars_mentions_le {f : Func} {opId : OpId} {scalars : List Expr} {attrs : CallAttrs}
    (hk : f.kind = .call opId scalars attrs) {v : Var} (hm : exprMentionsVarList v scalars = true) :
    v.id ≤ funcMaxVarId f := by
  have h1 := exprMentionsVarList_le_maxVarId v scalars hm
  unfold funcMaxVarId
  rw [hk]
  exact Nat.le_trans h1 (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))

/-! ### Box Operations & Helper Predicates -/

/-- Pad a shorter box to `rank` with empty intervals `[1, 0]` (used for external input demand boxes). -/
def padBoxEmpty (rank : Nat) (b : BoxExpr) : BoxExpr :=
  if b.length < rank then b ++ List.replicate (rank - b.length) emptyIntervalExpr
  else b.take rank

/-- Insert or replace a `(Var × BoxExpr)` binding in an association list. -/
def setBoxAssoc (m : List (Var × BoxExpr)) (v : Var) (box : BoxExpr) : List (Var × BoxExpr) :=
  match m with
  | [] => [(v, box)]
  | (k, prev) :: rest =>
    if k == v then (k, box) :: rest
    else (k, prev) :: setBoxAssoc rest v box

/-- Lookup a `BoxExpr` in an association list. -/
def getBoxAssoc (m : List (Var × BoxExpr)) (v : Var) : Option BoxExpr :=
  (m.find? (fun p => p.1 == v)).map Prod.snd

/-- Insert or empty-aware-union a `(Var × BoxExpr)` binding in an association list. -/
def unionBoxAssoc (m : List (Var × BoxExpr)) (v : Var) (box : BoxExpr) : List (Var × BoxExpr) :=
  match m with
  | [] => [(v, box)]
  | (k, prev) :: rest =>
    if k == v then (k, boxUnion prev box) :: rest
    else (k, prev) :: unionBoxAssoc rest v box

/-- Whether a `DimExpr.foldFactor` on an internal buffer is allowed in Stage 2:
    either default (`none` or `bufFoldFactor sym d`), or a constant positive integer
    validated against the live extent in Stage 3a (`SlideFold`). -/
def isAllowedInternalFold (sym : Var) (d : Nat) (ff : Option Expr) : Bool :=
  isDefaultDimFold sym d ff ||
  match ff with
  | some (.const k) => k > 0
  | _ => false

/-- Check whether an internal buffer's `DimExpr` uses only default bounds and stride,
    and either a default or constant positive `foldFactor`. -/
def isDefaultDimExpr (sym : Var) (d : Nat) (de : DimExpr) : Bool :=
  isDefaultDimBounds sym d de.bounds &&
  isDefaultDimStride sym d de.stride &&
  isAllowedInternalFold sym d de.foldFactor

/-- Check that a sanitizer replacement RHS is unconditionally total whenever external buffer symbols
    are bound to `.buf _` values (i.e., `bufField`, `bufferSizeBytes`, or `validateBuffer`, no `bufferAt`). -/
def isTotalSanReplacement (extSyms : List Var) : Expr → Bool
  | .bufField sym _ => sym ∈ extSyms
  | .intrinsic .bufferSizeBytes [some (.var sym)] => sym ∈ extSyms
  | .intrinsic .validateBuffer [some (.var sym)] => sym ∈ extSyms
  | _ => false

/-- Check that a sanitized expression does not reference any buffer symbol in `bufSyms`. -/
def exprHasNoBufSyms (bufSyms : List Var) (e : Expr) : Bool :=
  !exprUsesVarPred (fun v => v ∈ bufSyms) e

def intervalHasNoBufSyms (bufSyms : List Var) (iv : IntervalExpr) : Bool :=
  (match iv.min with | some e => exprHasNoBufSyms bufSyms e | none => true) &&
  (match iv.max with | some e => exprHasNoBufSyms bufSyms e | none => true)

def boxHasNoBufSyms (bufSyms : List Var) (box : BoxExpr) : Bool :=
  box.all (intervalHasNoBufSyms bufSyms)

def optExprListHasNoBufSyms (bufSyms : List Var) (xs : List (Option Expr)) : Bool :=
  !exprUsesVarPredOptList (fun v => v ∈ bufSyms) xs

def exprListHasNoBufSyms (bufSyms : List Var) (xs : List Expr) : Bool :=
  !exprUsesVarPredList (fun v => v ∈ bufSyms) xs

theorem exprHasNoBufSyms_imp {bufSyms : List Var} {e : Expr}
    (hnb : exprHasNoBufField e = true) (h : exprHasNoBufSyms bufSyms e = true)
    {v : Var} (hm : exprMentionsVar v e = true) : v ∉ bufSyms := by
  intro hmem
  have huses := exprMentionsVar_imp_usesVarPred (p := fun w => w ∈ bufSyms) (by simp [hmem]) e hnb hm
  simp [exprHasNoBufSyms, huses] at h

theorem optExprListHasNoBufSyms_imp {bufSyms : List Var} {xs : List (Option Expr)}
    (hnb : exprHasNoBufFieldOptList xs = true) (h : optExprListHasNoBufSyms bufSyms xs = true)
    {v : Var} (hm : exprMentionsVarOptList v xs = true) : v ∉ bufSyms := by
  intro hmem
  have huses := exprMentionsVarOptList_imp_usesVarPred (p := fun w => w ∈ bufSyms) (by simp [hmem]) xs hnb hm
  simp [optExprListHasNoBufSyms, huses] at h

theorem exprListHasNoBufSyms_imp {bufSyms : List Var} {xs : List Expr}
    (hnb : exprHasNoBufFieldList xs = true) (h : exprListHasNoBufSyms bufSyms xs = true)
    {v : Var} (hm : exprMentionsVarList v xs = true) : v ∉ bufSyms := by
  intro hmem
  have huses := exprMentionsVarList_imp_usesVarPred (p := fun w => w ∈ bufSyms) (by simp [hmem]) xs hnb hm
  simp [exprListHasNoBufSyms, huses] at h

theorem boxUnion_length (a b : BoxExpr) :
    (boxUnion a b).length = max a.length b.length := by
  simp [boxUnion]

theorem boxIntersect_length (a b : BoxExpr) :
    (boxIntersect a b).length = max a.length b.length := by
  simp [boxIntersect]

theorem padBoxEmpty_length (rank : Nat) (b : BoxExpr) :
    (padBoxEmpty rank b).length = rank := by
  unfold padBoxEmpty
  split <;> simp <;> omega

theorem isBoundedInterval_emptyInterval : isBoundedInterval emptyIntervalExpr = true := rfl

theorem isBoundedBox_emptyReplicate (n : Nat) :
    isBoundedBox (List.replicate n emptyIntervalExpr) = true := by
  unfold isBoundedBox
  rw [List.all_eq_true]
  intro iv hiv
  rw [List.mem_replicate] at hiv
  rw [hiv.2]; rfl

theorem isBoundedInterval_emptyAwareIntervalUnion {a b : IntervalExpr}
    (ha : isBoundedInterval a = true) (hb : isBoundedInterval b = true) :
    isBoundedInterval (emptyAwareIntervalUnion a b) = true := by
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at ha hb
  rcases ha with ⟨⟨la, hla⟩, ⟨ha', hha⟩⟩
  rcases hb with ⟨⟨lb, hlb⟩, ⟨hb', hhb⟩⟩
  simp [emptyAwareIntervalUnion, hla, hha, hlb, hhb, isBoundedInterval]

theorem isBoundedInterval_intersect {a b : IntervalExpr}
    (ha : isBoundedInterval a = true) (hb : isBoundedInterval b = true) :
    isBoundedInterval (IntervalExpr.intersect a b) = true := by
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at ha hb
  rcases ha with ⟨⟨la, hla⟩, ⟨ha', hha⟩⟩
  rcases hb with ⟨⟨lb, hlb⟩, ⟨hb', hhb⟩⟩
  simp [IntervalExpr.intersect, hla, hha, hlb, hhb, isBoundedInterval]

theorem isBoundedBox_boxUnion {a b : BoxExpr}
    (ha : isBoundedBox a = true) (hb : isBoundedBox b = true) :
    isBoundedBox (boxUnion a b) = true := by
  unfold isBoundedBox at ha hb ⊢
  rw [List.all_eq_true] at ha hb ⊢
  intro iv hiv
  simp only [boxUnion, List.mem_map, List.mem_range] at hiv
  rcases hiv with ⟨d, hd, rfl⟩
  cases h1 : a[d]? with
  | none =>
    cases h2 : b[d]? with
    | none =>
      have ha' : a.length ≤ d := List.getElem?_eq_none_iff.mp h1
      have hb' : b.length ≤ d := List.getElem?_eq_none_iff.mp h2
      omega
    | some ib => exact hb ib (List.mem_of_getElem? h2)
  | some ia =>
    cases h2 : b[d]? with
    | none => exact ha ia (List.mem_of_getElem? h1)
    | some ib =>
      exact isBoundedInterval_emptyAwareIntervalUnion
        (ha ia (List.mem_of_getElem? h1)) (hb ib (List.mem_of_getElem? h2))

theorem isBoundedBox_boxIntersect {a b : BoxExpr}
    (ha : isBoundedBox a = true) (hb : isBoundedBox b = true) :
    isBoundedBox (boxIntersect a b) = true := by
  unfold isBoundedBox at ha hb ⊢
  rw [List.all_eq_true] at ha hb ⊢
  intro iv hiv
  simp only [boxIntersect, List.mem_map, List.mem_range] at hiv
  rcases hiv with ⟨d, hd, rfl⟩
  cases h1 : a[d]? with
  | none =>
    cases h2 : b[d]? with
    | none =>
      have ha' : a.length ≤ d := List.getElem?_eq_none_iff.mp h1
      have hb' : b.length ≤ d := List.getElem?_eq_none_iff.mp h2
      omega
    | some ib => exact hb ib (List.mem_of_getElem? h2)
  | some ia =>
    cases h2 : b[d]? with
    | none => exact ha ia (List.mem_of_getElem? h1)
    | some ib =>
      exact isBoundedInterval_intersect
        (ha ia (List.mem_of_getElem? h1)) (hb ib (List.mem_of_getElem? h2))

theorem isBoundedBox_take {box : BoxExpr} (h : isBoundedBox box = true) (k : Nat) :
    isBoundedBox (box.take k) = true := by
  unfold isBoundedBox at h ⊢
  rw [List.all_eq_true] at h ⊢
  intro iv hiv
  exact h iv (List.mem_of_mem_take hiv)

theorem mem_list_set_imp {α : Type} :
    ∀ {l : List α} {d : Nat} {v x : α}, x ∈ l.set d v → x ∈ l ∨ x = v
  | [], _, _, _, h => by simp at h
  | a :: rest, 0, v, x, h => by
    simp only [List.set_cons_zero, List.mem_cons] at h
    rcases h with rfl | hr
    · exact Or.inr rfl
    · exact Or.inl (List.mem_cons_of_mem _ hr)
  | a :: rest, d + 1, v, x, h => by
    simp only [List.set_cons_succ, List.mem_cons] at h
    rcases h with rfl | hr
    · exact Or.inl List.mem_cons_self
    · exact (mem_list_set_imp hr).imp (List.mem_cons_of_mem _) id

theorem isBoundedBox_set {box : BoxExpr} {d : Nat} {iv : IntervalExpr}
    (hb : isBoundedBox box = true) (hiv : isBoundedInterval iv = true) :
    isBoundedBox (box.set d iv) = true := by
  unfold isBoundedBox at hb ⊢
  rw [List.all_eq_true] at hb ⊢
  intro x hx
  rcases mem_list_set_imp hx with hmem | rfl
  · exact hb x hmem
  · exact hiv

theorem boxSafe_emptyInterval {okVar : Var → Prop} :
    IntervalSafe okVar emptyIntervalExpr :=
  ⟨fun _ h => by simp [emptyIntervalExpr] at h; subst h; exact exprSafe_const _ 1,
   fun _ h => by simp [emptyIntervalExpr] at h; subst h; exact exprSafe_const _ 0⟩

theorem boxSafe_replicate_empty {okVar : Var → Prop} (n : Nat) :
    BoxSafe okVar (List.replicate n emptyIntervalExpr) := by
  intro iv hiv
  rw [List.mem_replicate] at hiv
  rw [hiv.2]; exact boxSafe_emptyInterval

theorem boxSafe_padBoxEmpty {okVar : Var → Prop} {rank : Nat} {b : BoxExpr}
    (hb : BoxSafe okVar b) : BoxSafe okVar (padBoxEmpty rank b) := by
  unfold padBoxEmpty
  split
  · intro iv hiv
    rcases List.mem_append.mp hiv with h1 | h2
    · exact hb iv h1
    · exact boxSafe_replicate_empty _ iv h2
  · intro iv hiv
    exact hb iv (List.mem_of_mem_take hiv)

theorem boxSafe_take {okVar : Var → Prop} {box : BoxExpr} (hb : BoxSafe okVar box) (k : Nat) :
    BoxSafe okVar (box.take k) :=
  fun iv hiv => hb iv (List.mem_of_mem_take hiv)

theorem boxSafe_set {okVar : Var → Prop} {box : BoxExpr} {d : Nat} {iv : IntervalExpr}
    (hb : BoxSafe okVar box) (hiv : IntervalSafe okVar iv) :
    BoxSafe okVar (box.set d iv) := by
  intro x hx
  rcases mem_list_set_imp hx with hmem | rfl
  · exact hb x hmem
  · exact hiv

theorem getBoxAssoc_set_self (m : List (Var × BoxExpr)) (v : Var) (box : BoxExpr) :
    getBoxAssoc (setBoxAssoc m v box) v = some box := by
  induction m with
  | nil => simp [setBoxAssoc, getBoxAssoc]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    unfold setBoxAssoc
    by_cases hkv : (k == v) = true
    · simp only [hkv, ↓reduceIte, getBoxAssoc, List.find?_cons]
      simp
    · simp only [hkv, Bool.false_eq_true, ↓reduceIte, getBoxAssoc, List.find?_cons]
      simpa [getBoxAssoc] using ih

theorem getBoxAssoc_set_ne (m : List (Var × BoxExpr)) {v w : Var} (box : BoxExpr) (hne : w ≠ v) :
    getBoxAssoc (setBoxAssoc m v box) w = getBoxAssoc m w := by
  induction m with
  | nil =>
    have hbf : (v == w) = false := beq_false_of_ne hne.symm
    simp [setBoxAssoc, getBoxAssoc, hbf]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    unfold setBoxAssoc
    by_cases hkv : (k == v) = true
    · have hkw : (k == w) = false := beq_false_of_ne (by rw [beq_iff_eq.mp hkv]; exact hne.symm)
      simp only [hkv, ↓reduceIte, getBoxAssoc, List.find?_cons, hkw]
    · simp only [hkv, Bool.false_eq_true, ↓reduceIte, getBoxAssoc, List.find?_cons]
      by_cases hkw : (k == w) = true
      · simp [hkw]
      · simp only [hkw]; simpa [getBoxAssoc] using ih

theorem getBoxAssoc_union_self (m : List (Var × BoxExpr)) (v : Var) (box : BoxExpr) :
    getBoxAssoc (unionBoxAssoc m v box) v =
      match getBoxAssoc m v with
      | some prev => some (boxUnion prev box)
      | none => some box := by
  induction m with
  | nil => simp [unionBoxAssoc, getBoxAssoc]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    unfold unionBoxAssoc
    by_cases hkv : (k == v) = true
    · simp only [hkv, ↓reduceIte, getBoxAssoc, List.find?_cons]
      simp
    · simp only [hkv, Bool.false_eq_true, ↓reduceIte, getBoxAssoc, List.find?_cons]
      simpa [getBoxAssoc] using ih

theorem getBoxAssoc_union_ne (m : List (Var × BoxExpr)) {v w : Var} (box : BoxExpr) (hne : w ≠ v) :
    getBoxAssoc (unionBoxAssoc m v box) w = getBoxAssoc m w := by
  induction m with
  | nil =>
    have hbf : (v == w) = false := beq_false_of_ne hne.symm
    simp [unionBoxAssoc, getBoxAssoc, hbf]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    unfold unionBoxAssoc
    by_cases hkv : (k == v) = true
    · have hkw : (k == w) = false := beq_false_of_ne (by rw [beq_iff_eq.mp hkv]; exact hne.symm)
      simp only [hkv, ↓reduceIte, getBoxAssoc, List.find?_cons, hkw]
    · simp only [hkv, Bool.false_eq_true, ↓reduceIte, getBoxAssoc, List.find?_cons]
      by_cases hkw : (k == w) = true
      · simp [hkw]
      · simp only [hkw]; simpa [getBoxAssoc] using ih

theorem evalPureBox_emptyReplicate (fnEnv : PureExprEnv) (ρ : Env) (n : Nat) :
    evalPureBox fnEnv ρ (List.replicate n emptyIntervalExpr) =
      .ok (List.replicate n (some 1, some 0)) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [List.replicate_succ, evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure]
    have h1 : evalPureInterval fnEnv ρ emptyIntervalExpr = .ok (some 1, some 0) :=
      (evalPureInterval_iff ..).mpr ⟨evalPureInt_const fnEnv ρ 1, evalPureInt_const fnEnv ρ 0⟩
    rw [h1]
    simp only [evalPureBox] at ih
    rw [ih]

theorem evalPureBox_padBoxEmpty {fnEnv : PureExprEnv} {ρ : Env} {rank : Nat} {b : BoxExpr}
    {eb : List (Option Int × Option Int)}
    (hev : evalPureBox fnEnv ρ b = .ok eb) :
    evalPureBox fnEnv ρ (padBoxEmpty rank b) =
      .ok (if b.length < rank then eb ++ List.replicate (rank - b.length) (some 1, some 0)
           else eb.take rank) := by
  have hMapAppend : ∀ (xs ys : BoxExpr) (exs eys : List (Option Int × Option Int)),
      evalPureBox fnEnv ρ xs = .ok exs → evalPureBox fnEnv ρ ys = .ok eys →
      evalPureBox fnEnv ρ (xs ++ ys) = .ok (exs ++ eys) := by
    intro xs
    induction xs with
    | nil =>
      intro ys exs eys hx hy
      simp [evalPureBox, pure, Except.pure] at hx; subst hx; simpa using hy
    | cons x rest ih =>
      intro ys exs eys hx hy
      simp only [List.cons_append, evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at hx ⊢
      cases h1 : evalPureInterval fnEnv ρ x with
      | error err => simp [h1] at hx
      | ok ox =>
        simp only [h1] at hx
        cases h2 : rest.mapM (evalPureInterval fnEnv ρ) with
        | error err => simp [h2] at hx
        | ok ors =>
          simp only [h2, Except.ok.injEq] at hx; subst hx
          have hih := ih ys ors eys h2 hy
          simp only [evalPureBox] at hih
          simp [hih]
  have hMapTake : ∀ (k : Nat) (xs : BoxExpr) (exs : List (Option Int × Option Int)),
      evalPureBox fnEnv ρ xs = .ok exs →
      evalPureBox fnEnv ρ (xs.take k) = .ok (exs.take k) := by
    intro k
    induction k with
    | zero => intro xs exs _; simp [evalPureBox, pure, Except.pure]
    | succ k' ih =>
      intro xs exs h
      cases xs with
      | nil => simp [evalPureBox, pure, Except.pure] at h; subst h; simp [evalPureBox, pure, Except.pure]
      | cons x rest =>
        simp only [List.take_succ_cons, evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at h ⊢
        cases h1 : evalPureInterval fnEnv ρ x with
        | error err => simp [h1] at h
        | ok ox =>
          simp only [h1] at h
          cases h2 : rest.mapM (evalPureInterval fnEnv ρ) with
          | error err => simp [h2] at h
          | ok ors =>
            simp only [h2, Except.ok.injEq] at h; subst h
            have hih := ih rest ors h2
            simp only [evalPureBox] at hih
            simp [hih]
  unfold padBoxEmpty
  split
  · exact hMapAppend b _ eb _ hev (evalPureBox_emptyReplicate fnEnv ρ _)
  · exact hMapTake rank b eb hev

theorem evalPureInt_binOp_inv_ex {fnEnv : PureExprEnv} {ρ : Env}
    {op : BinOp} {e1 e2 : Expr} {r : Int}
    (hp1 : isPureExpr e1 = true) (hp2 : isPureExpr e2 = true)
    (hr : evalPureInt fnEnv ρ (.binOp op e1 e2) = .ok r)
    (hop : op = .lt ∨ op = .min ∨ op = .max) :
    ∃ x1 x2 : Int, evalPureInt fnEnv ρ e1 = .ok x1 ∧ evalPureInt fnEnv ρ e2 = .ok x2 ∧
      evalBinOp op (.int x1) (.int x2) = .ok (.int r) := by
  unfold evalPureInt evalPureExpr at hr ⊢
  simp only [evalExpr, bind, Except.bind] at hr
  rw [evalExpr_eq_evalPureExpr hp1] at hr
  cases h1 : evalPureExpr fnEnv ρ e1 with
  | error _ => simp [h1, Except.map] at hr
  | ok v1 =>
    simp only [h1, Except.map] at hr
    rw [evalExpr_eq_evalPureExpr hp2] at hr
    cases h2 : evalPureExpr fnEnv ρ e2 with
    | error _ => simp [h2, Except.map] at hr
    | ok v2 =>
      simp only [h2, Except.map] at hr
      cases h3 : evalBinOp op v1 v2 with
      | error _ => simp [h3] at hr
      | ok v3 =>
        simp only [h3] at hr
        cases v3 with
        | buf _ | ptr _ | task _ => simp at hr
        | int rv =>
          simp only [Except.ok.injEq] at hr; subst hr
          cases v1 with
          | buf _ | ptr _ | task _ => rcases hop with rfl | rfl | rfl <;> simp [evalBinOp] at h3
          | int x1 =>
            cases v2 with
            | buf _ | ptr _ | task _ => rcases hop with rfl | rfl | rfl <;> simp [evalBinOp] at h3
            | int x2 =>
              refine ⟨x1, x2, ?_, ?_, h3⟩
              · change (do let v ← evalPureExpr fnEnv ρ e1; match v with | .int n => .ok n | _ => _) = .ok x1
                simp [h1, bind, Except.bind]
              · change (do let v ← evalPureExpr fnEnv ρ e2; match v with | .int n => .ok n | _ => _) = .ok x2
                simp [h2, bind, Except.bind]

theorem evalPureInt_select_inv_ex {fnEnv : PureExprEnv} {ρ : Env}
    {c t f : Expr} {r : Int}
    (hpc : isPureExpr c = true) (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (hr : evalPureInt fnEnv ρ (.select c t f) = .ok r) :
    ∃ vc : RuntimeVal, evalPureExpr fnEnv ρ c = .ok vc ∧
      (if vc.isTruthy then evalPureInt fnEnv ρ t = .ok r else evalPureInt fnEnv ρ f = .ok r) := by
  unfold evalPureInt evalPureExpr at hr ⊢
  simp only [evalExpr, bind, Except.bind] at hr
  rw [evalExpr_eq_evalPureExpr hpc] at hr
  cases hc : evalPureExpr fnEnv ρ c with
  | error _ => simp [hc, Except.map] at hr
  | ok vc =>
    simp only [hc, Except.map] at hr
    refine ⟨vc, hc, ?_⟩
    by_cases htr : vc.isTruthy = true
    · simp only [htr, ↓reduceIte] at hr ⊢
      rw [evalExpr_eq_evalPureExpr hpt] at hr
      cases ht : evalPureExpr fnEnv ρ t with
      | error _ => simp [ht, Except.map] at hr
      | ok vt =>
        simp only [ht, Except.map] at hr
        change (do let v ← evalPureExpr fnEnv ρ t; match v with | .int n => .ok n | _ => _) = .ok r
        simp only [ht, bind, Except.bind]
        exact hr
    · simp only [htr] at hr ⊢
      rw [evalExpr_eq_evalPureExpr hpf] at hr
      cases hf : evalPureExpr fnEnv ρ f with
      | error _ => simp [hf, Except.map] at hr
      | ok vf =>
        simp only [hf, Except.map] at hr
        change (do let v ← evalPureExpr fnEnv ρ f; match v with | .int n => .ok n | _ => _) = .ok r
        simp only [hf, bind, Except.bind]
        exact hr

/-- Converse evaluation lemma for bounded `emptyAwareIntervalUnion`:
    because both `hiA < loA` and `hiB < loB` / `loB, hiB` are evaluated strictly,
    a successful evaluation of `emptyAwareIntervalUnion a b` guarantees both `a` and `b`
    evaluate cleanly and the result equals `optIntervalEmptyAwareUnion`. -/
theorem evalPureInterval_emptyAwareIntervalUnion_inv {fnEnv : PureExprEnv} {ρ : Env}
    {a b : IntervalExpr} {u : Option Int × Option Int}
    (haB : isBoundedInterval a = true) (hbB : isBoundedInterval b = true)
    (haSafe : IntervalSafe (fun _ => True) a) (hbSafe : IntervalSafe (fun _ => True) b)
    (hu : evalPureInterval fnEnv ρ (emptyAwareIntervalUnion a b) = .ok u) :
    ∃ (loA hiA loB hiB : Int),
      evalPureInterval fnEnv ρ a = .ok (some loA, some hiA) ∧
      evalPureInterval fnEnv ρ b = .ok (some loB, some hiB) ∧
      u = optIntervalEmptyAwareUnion (some loA, some hiA) (some loB, some hiB) := by
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at haB hbB
  rcases haB with ⟨⟨la, hla⟩, ⟨ha, hha⟩⟩
  rcases hbB with ⟨⟨lb, hlb⟩, ⟨hb, hhb⟩⟩
  have huOrig := hu
  simp only [emptyAwareIntervalUnion, hla, hha, hlb, hhb] at hu
  rcases u with ⟨u1, u2⟩
  rw [evalPureInterval_iff] at hu
  rcases hu with ⟨hLo, hHi⟩
  cases u1 with
  | none => simp [OptEndpointEval] at hLo
  | some vLo =>
    cases u2 with
    | none => simp [OptEndpointEval] at hHi
    | some vHi =>
      dsimp only [OptEndpointEval] at hLo hHi
      have hpLa := (haSafe.1 la hla).1
      have hpHa := (haSafe.2 ha hha).1
      have hpLb := (hbSafe.1 lb hlb).1
      have hpHb := (hbSafe.2 hb hhb).1
      have hpLtA : isPureExpr (.lt ha la) = true := by simp [Expr.lt, isPureExpr, hpHa, hpLa]
      have hpLtB : isPureExpr (.lt hb lb) = true := by simp [Expr.lt, isPureExpr, hpHb, hpLb]
      have hpElseLo : isPureExpr (.select (.lt hb lb) la (.min la lb)) = true := by
        simp [Expr.min, isPureExpr, hpLtB, hpLa, hpLb]
      have hpElseHi : isPureExpr (.select (.lt hb lb) ha (.max ha hb)) = true := by
        simp [Expr.max, isPureExpr, hpLtB, hpHa, hpHb]
      have hLtAsInt : ∀ {e1 e2 : Expr} {vc : RuntimeVal},
          isPureExpr e1 = true → isPureExpr e2 = true →
          evalPureExpr fnEnv ρ (.lt e1 e2) = .ok vc →
          ∃ n : Int, vc = .int n ∧ evalPureInt fnEnv ρ (.lt e1 e2) = .ok n := by
        intro e1 e2 vc hp1 hp2 hlt
        have hlt' := hlt
        unfold evalPureExpr at hlt'
        simp only [Expr.lt, evalExpr, bind, Except.bind] at hlt'
        rw [evalExpr_eq_evalPureExpr hp1] at hlt'
        cases h1 : evalPureExpr fnEnv ρ e1 with
        | error _ => simp [h1, Except.map] at hlt'
        | ok va =>
          simp only [h1, Except.map] at hlt'
          rw [evalExpr_eq_evalPureExpr hp2] at hlt'
          cases h2 : evalPureExpr fnEnv ρ e2 with
          | error _ => simp [h2, Except.map] at hlt'
          | ok vb =>
            simp only [h2, Except.map] at hlt'
            cases va with | buf _ | ptr _ | task _ => simp [evalBinOp] at hlt' | int ia =>
            cases vb with | buf _ | ptr _ | task _ => simp [evalBinOp] at hlt' | int ib =>
            simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hlt'; subst hlt'
            exact ⟨ofBool (decide (ia < ib)), rfl, by unfold evalPureInt; simp [hlt, bind, Except.bind]⟩
      obtain ⟨vcA, hEvCondA, hBranchLo⟩ := evalPureInt_select_inv_ex hpLtA hpLb hpElseLo hLo
      obtain ⟨vcA', hEvCondA', hBranchHi⟩ := evalPureInt_select_inv_ex hpLtA hpHb hpElseHi hHi
      rw [hEvCondA] at hEvCondA'; simp only [Except.ok.injEq] at hEvCondA'; subst hEvCondA'
      obtain ⟨nA, rfl, hIntLtA⟩ := hLtAsInt hpHa hpLa hEvCondA
      obtain ⟨hiA, loA, hEvHiA, hEvLoA, hBinLtA⟩ :=
        evalPureInt_binOp_inv_ex hpHa hpLa hIntLtA (Or.inl rfl)
      simp only [evalBinOp, evalIntBinOp, Except.ok.injEq, RuntimeVal.int.injEq] at hBinLtA
      have hEvalA : evalPureInterval fnEnv ρ a = .ok (some loA, some hiA) :=
        (evalPureInterval_iff ..).mpr ⟨by simpa [hla, OptEndpointEval] using hEvLoA,
                                       by simpa [hha, OptEndpointEval] using hEvHiA⟩
      by_cases hAEmpty : hiA < loA
      · have hTr : (RuntimeVal.int nA).isTruthy = true := by
          rw [← hBinLtA]; simp [RuntimeVal.isTruthy, ofBool, hAEmpty]
        simp only [hTr, ↓reduceIte] at hBranchLo hBranchHi
        have hEvalB : evalPureInterval fnEnv ρ b = .ok (some vLo, some vHi) :=
          (evalPureInterval_iff ..).mpr ⟨by simpa [hlb, OptEndpointEval] using hBranchLo,
                                         by simpa [hhb, OptEndpointEval] using hBranchHi⟩
        exact ⟨loA, hiA, vLo, vHi, hEvalA, hEvalB, by simp [optIntervalEmptyAwareUnion, hAEmpty]⟩
      · have hTr : (RuntimeVal.int nA).isTruthy = false := by
          rw [← hBinLtA]; simp [RuntimeVal.isTruthy, ofBool, hAEmpty]
        simp only [hTr, Bool.false_eq_true, ↓reduceIte] at hBranchLo hBranchHi
        have hpMin : isPureExpr (.min la lb) = true := by simp [Expr.min, isPureExpr, hpLa, hpLb]
        obtain ⟨vcB, hEvCondB, _⟩ := evalPureInt_select_inv_ex hpLtB hpLa hpMin hBranchLo
        obtain ⟨nB, rfl, hIntLtB⟩ := hLtAsInt hpHb hpLb hEvCondB
        obtain ⟨hiB, loB, hEvHiB, hEvLoB, _⟩ :=
          evalPureInt_binOp_inv_ex hpHb hpLb hIntLtB (Or.inl rfl)
        have hEvalB : evalPureInterval fnEnv ρ b = .ok (some loB, some hiB) :=
          (evalPureInterval_iff ..).mpr ⟨by simpa [hlb, OptEndpointEval] using hEvLoB,
                                         by simpa [hhb, OptEndpointEval] using hEvHiB⟩
        have hEqU := evalPureInterval_emptyAwareIntervalUnion haSafe hbSafe hEvalA hEvalB
        rw [huOrig] at hEqU; simp only [Except.ok.injEq] at hEqU
        exact ⟨loA, hiA, loB, hiB, hEvalA, hEvalB, hEqU⟩

theorem evalPureInterval_intersect_inv {fnEnv : PureExprEnv} {ρ : Env}
    {a b : IntervalExpr} {u : Option Int × Option Int}
    (haB : isBoundedInterval a = true) (hbB : isBoundedInterval b = true)
    (haSafe : IntervalSafe (fun _ => True) a) (hbSafe : IntervalSafe (fun _ => True) b)
    (hu : evalPureInterval fnEnv ρ (IntervalExpr.intersect a b) = .ok u) :
    ∃ (loA hiA loB hiB : Int),
      evalPureInterval fnEnv ρ a = .ok (some loA, some hiA) ∧
      evalPureInterval fnEnv ρ b = .ok (some loB, some hiB) ∧
      u = optIntervalIntersect (some loA, some hiA) (some loB, some hiB) := by
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at haB hbB
  rcases haB with ⟨⟨la, hla⟩, ⟨ha, hha⟩⟩
  rcases hbB with ⟨⟨lb, hlb⟩, ⟨hb, hhb⟩⟩
  simp only [IntervalExpr.intersect, hla, hha, hlb, hhb] at hu
  rcases u with ⟨u1, u2⟩
  rw [evalPureInterval_iff] at hu
  rcases hu with ⟨hLo, hHi⟩
  cases u1 with
  | none => simp [OptEndpointEval] at hLo
  | some vLo =>
    cases u2 with
    | none => simp [OptEndpointEval] at hHi
    | some vHi =>
      dsimp only [OptEndpointEval] at hLo hHi
      obtain ⟨loA, loB, hEvLoA, hEvLoB, hMax⟩ :=
        evalPureInt_binOp_inv_ex (haSafe.1 la hla).1 (hbSafe.1 lb hlb).1 hLo (Or.inr (Or.inr rfl))
      obtain ⟨hiA, hiB, hEvHiA, hEvHiB, hMin⟩ :=
        evalPureInt_binOp_inv_ex (haSafe.2 ha hha).1 (hbSafe.2 hb hhb).1 hHi (Or.inr (Or.inl rfl))
      simp only [evalBinOp, Except.ok.injEq, RuntimeVal.int.injEq] at hMax hMin
      refine ⟨loA, hiA, loB, hiB,
        (evalPureInterval_iff ..).mpr ⟨by simpa [hla, OptEndpointEval] using hEvLoA,
                                       by simpa [hha, OptEndpointEval] using hEvHiA⟩,
        (evalPureInterval_iff ..).mpr ⟨by simpa [hlb, OptEndpointEval] using hEvLoB,
                                       by simpa [hhb, OptEndpointEval] using hEvHiB⟩,
        by simp [optIntervalIntersect, ← hMax, ← hMin, evalIntBinOp]⟩

theorem evalPureBox_of_getElem?_ok {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (xs : BoxExpr),
      (∀ (d : Nat) (iv : IntervalExpr), xs[d]? = some iv → ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi) →
      ∃ ys, evalPureBox fnEnv ρ xs = .ok ys
  | [], _ => ⟨[], rfl⟩
  | x :: rest, h => by
    obtain ⟨ox, hox⟩ := h 0 x rfl
    obtain ⟨ys, hys⟩ := evalPureBox_of_getElem?_ok rest (fun d iv hd => h (d + 1) iv (by simpa using hd))
    refine ⟨ox :: ys, ?_⟩
    simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at hys ⊢
    rw [hox, hys]

theorem evalPureBox_boxUnion_inv {fnEnv : PureExprEnv} {ρ : Env}
    {a b : BoxExpr} {eu : List (Option Int × Option Int)}
    (hLen : a.length = b.length)
    (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (hu : evalPureBox fnEnv ρ (boxUnion a b) = .ok eu) :
    ∃ va vb,
      evalPureBox fnEnv ρ a = .ok va ∧
      evalPureBox fnEnv ρ b = .ok vb ∧
      (∀ c, MathBuf.CoordInOptBox va c → MathBuf.CoordInOptBox eu c) ∧
      (∀ c, MathBuf.CoordInOptBox vb c → MathBuf.CoordInOptBox eu c) := by
  obtain ⟨_, hU⟩ := evalPureBox_getElem?_ok hu
  have hStep : ∀ (d : Nat) (ia ib : IntervalExpr), a[d]? = some ia → b[d]? = some ib →
      ∃ loA hiA loB hiB, evalPureInterval fnEnv ρ ia = .ok (some loA, some hiA) ∧
        evalPureInterval fnEnv ρ ib = .ok (some loB, some hiB) := by
    intro d ia ib haD hbD
    have hd : d < max a.length b.length := by
      have := (List.getElem?_eq_some_iff.mp haD).1; omega
    have hget : (boxUnion a b)[d]? = some (emptyAwareIntervalUnion ia ib) := by
      simp [boxUnion, List.getElem?_range hd, haD, hbD]
    obtain ⟨oiU, _, hevU⟩ := hU d _ hget
    have haB' : isBoundedInterval ia = true := (List.all_eq_true.mp haB) ia (List.mem_of_getElem? haD)
    have hbB' : isBoundedInterval ib = true := (List.all_eq_true.mp hbB) ib (List.mem_of_getElem? hbD)
    obtain ⟨loA, hiA, loB, hiB, hA, hB, _⟩ := evalPureInterval_emptyAwareIntervalUnion_inv
      haB' hbB' (haS ia (List.mem_of_getElem? haD)) (hbS ib (List.mem_of_getElem? hbD)) hevU
    exact ⟨loA, hiA, loB, hiB, hA, hB⟩
  obtain ⟨va, hva⟩ := evalPureBox_of_getElem?_ok a fun d ia haD => by
    have hlt : d < b.length := by have := (List.getElem?_eq_some_iff.mp haD).1; omega
    obtain ⟨loA, hiA, _, _, hA, _⟩ := hStep d ia b[d] haD (List.getElem?_eq_getElem hlt)
    exact ⟨_, hA⟩
  obtain ⟨vb, hvb⟩ := evalPureBox_of_getElem?_ok b fun d ib hbD => by
    have hlt : d < a.length := by have := (List.getElem?_eq_some_iff.mp hbD).1; omega
    obtain ⟨_, _, loB, hiB, _, hB⟩ := hStep d a[d] ib (List.getElem?_eq_getElem hlt) hbD
    exact ⟨_, hB⟩
  exact ⟨va, vb, hva, hvb,
    fun c hc => boxUnion_sound_left (by omega) haS hbS hva hvb hu hc,
    fun c hc => boxUnion_sound_right (by omega) haS hbS hva hvb hu hc⟩

theorem evalPureBox_boxIntersect_inv {fnEnv : PureExprEnv} {ρ : Env}
    {a b : BoxExpr} {ei : List (Option Int × Option Int)}
    (hLen : a.length = b.length)
    (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (hi : evalPureBox fnEnv ρ (boxIntersect a b) = .ok ei) :
    ∃ va vb,
      evalPureBox fnEnv ρ a = .ok va ∧
      evalPureBox fnEnv ρ b = .ok vb ∧
      (∀ c, MathBuf.CoordInOptBox ei c ↔ MathBuf.CoordInOptBox va c ∧ MathBuf.CoordInOptBox vb c) := by
  obtain ⟨hLenI, hI⟩ := evalPureBox_getElem?_ok hi
  have hStep : ∀ (d : Nat) (ia ib : IntervalExpr), a[d]? = some ia → b[d]? = some ib →
      ∃ loA hiA loB hiB oiI,
        ei[d]? = some oiI ∧
        evalPureInterval fnEnv ρ ia = .ok (some loA, some hiA) ∧
        evalPureInterval fnEnv ρ ib = .ok (some loB, some hiB) ∧
        oiI = optIntervalIntersect (some loA, some hiA) (some loB, some hiB) := by
    intro d ia ib haD hbD
    have hd : d < max a.length b.length := by
      have := (List.getElem?_eq_some_iff.mp haD).1; omega
    have hget : (boxIntersect a b)[d]? = some (IntervalExpr.intersect ia ib) := by
      simp [boxIntersect, List.getElem?_range hd, haD, hbD]
    obtain ⟨oiI, hoiI, hevI⟩ := hI d _ hget
    have haB' : isBoundedInterval ia = true := (List.all_eq_true.mp haB) ia (List.mem_of_getElem? haD)
    have hbB' : isBoundedInterval ib = true := (List.all_eq_true.mp hbB) ib (List.mem_of_getElem? hbD)
    obtain ⟨loA, hiA, loB, hiB, hA, hB, hEq⟩ := evalPureInterval_intersect_inv
      haB' hbB' (haS ia (List.mem_of_getElem? haD)) (hbS ib (List.mem_of_getElem? hbD)) hevI
    exact ⟨loA, hiA, loB, hiB, oiI, hoiI, hA, hB, hEq⟩
  obtain ⟨va, hva⟩ := evalPureBox_of_getElem?_ok a fun d ia haD => by
    have hlt : d < b.length := by have := (List.getElem?_eq_some_iff.mp haD).1; omega
    obtain ⟨loA, hiA, _, _, _, _, hA, _, _⟩ := hStep d ia b[d] haD (List.getElem?_eq_getElem hlt)
    exact ⟨_, hA⟩
  obtain ⟨vb, hvb⟩ := evalPureBox_of_getElem?_ok b fun d ib hbD => by
    have hlt : d < a.length := by have := (List.getElem?_eq_some_iff.mp hbD).1; omega
    obtain ⟨_, _, loB, hiB, _, _, _, hB, _⟩ := hStep d a[d] ib (List.getElem?_eq_getElem hlt) hbD
    exact ⟨_, hB⟩
  obtain ⟨hLenA, hMapA⟩ := evalPureBox_getElem?_ok hva
  obtain ⟨hLenB, hMapB⟩ := evalPureBox_getElem?_ok hvb
  refine ⟨va, vb, hva, hvb, fun c => ⟨fun hc => ⟨?_, ?_⟩, fun ⟨hcA, hcB⟩ => boxIntersect_sound hbS hva hvb hi hcA hcB⟩⟩
  · intro d lA hA hdA
    have hltA : d < a.length := by have := (List.getElem?_eq_some_iff.mp hdA).1; omega
    have hltB : d < b.length := by omega
    obtain ⟨loA, hiA, loB, hiB, oiI, hoiI, hEvA, _, hEq⟩ :=
      hStep d a[d] b[d] (List.getElem?_eq_getElem hltA) (List.getElem?_eq_getElem hltB)
    obtain ⟨oiA, hoiA, hEvA'⟩ := hMapA d a[d] (List.getElem?_eq_getElem hltA)
    rw [hdA] at hoiA; simp at hoiA; subst hoiA
    rw [hEvA] at hEvA'; simp at hEvA'; rcases hEvA' with ⟨rfl, rfl⟩
    have hcI : OptIntervalContains oiI (c.getD d 0) := by rcases oiI with ⟨lI, hI'⟩; exact hc d lI hI' hoiI
    rw [hEq] at hcI
    exact ((optIntervalIntersect_contains_iff ..).mp hcI).1
  · intro d lB hB hdB
    have hltB : d < b.length := by have := (List.getElem?_eq_some_iff.mp hdB).1; omega
    have hltA : d < a.length := by omega
    obtain ⟨loA, hiA, loB, hiB, oiI, hoiI, _, hEvB, hEq⟩ :=
      hStep d a[d] b[d] (List.getElem?_eq_getElem hltA) (List.getElem?_eq_getElem hltB)
    obtain ⟨oiB, hoiB, hEvB'⟩ := hMapB d b[d] (List.getElem?_eq_getElem hltB)
    rw [hdB] at hoiB; simp at hoiB; subst hoiB
    rw [hEvB] at hEvB'; simp at hEvB'; rcases hEvB' with ⟨rfl, rfl⟩
    have hcI : OptIntervalContains oiI (c.getD d 0) := by rcases oiI with ⟨lI, hI'⟩; exact hc d lI hI' hoiI
    rw [hEq] at hcI
    exact ((optIntervalIntersect_contains_iff ..).mp hcI).2

theorem optIntervalIntersect_subset_left (a b : Option Int × Option Int) :
    OptIntervalSubset (optIntervalIntersect a b) a := by
  rcases a with ⟨la, ha⟩
  rcases b with ⟨lb, hb⟩
  unfold optIntervalIntersect OptIntervalSubset
  cases la <;> cases lb <;> cases ha <;> cases hb <;> simp

theorem optIntervalIntersect_subset_right (a b : Option Int × Option Int) :
    OptIntervalSubset (optIntervalIntersect a b) b := by
  rcases a with ⟨la, ha⟩
  rcases b with ⟨lb, hb⟩
  unfold optIntervalIntersect OptIntervalSubset
  cases la <;> cases lb <;> cases ha <;> cases hb <;> simp

theorem boxIntersect_mono_bounded {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {targetBox : Box}
    (hbSafe : BoxSafe (fun _ => True) b)
    (hA : ∀ (d : Nat) (ia : IntervalExpr) (tiv : Interval),
      a[d]? = some ia → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ia = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max))
    (hB : ∀ (d : Nat) (ib : IntervalExpr) (tiv : Interval),
      b[d]? = some ib → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ib = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max)) :
    ∀ (d : Nat) (ii : IntervalExpr) (tiv : Interval),
      (boxIntersect a b)[d]? = some ii → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ii = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max) := by
  intro d ii tiv hii htiv
  by_cases hlt : d < max a.length b.length
  · simp only [boxIntersect, List.getElem?_map, List.getElem?_range hlt, Option.map_some, Option.some.injEq] at hii
    subst hii
    cases h1 : a[d]? with
    | none =>
      cases h2 : b[d]? with
      | none =>
        have ha' : a.length ≤ d := List.getElem?_eq_none_iff.mp h1
        have hb' : b.length ≤ d := List.getElem?_eq_none_iff.mp h2
        omega
      | some ib => exact hB d ib tiv h2 htiv
    | some ia =>
      cases h2 : b[d]? with
      | none => exact hA d ia tiv h1 htiv
      | some ib =>
        obtain ⟨oiA, hevA, _⟩ := hA d ia tiv h1 htiv
        obtain ⟨oiB, hevB, hsubB⟩ := hB d ib tiv h2 htiv
        exact ⟨optIntervalIntersect oiA oiB,
          evalPureInterval_intersect (hbSafe ib (List.mem_of_getElem? h2)) hevA hevB,
          optIntervalSubset_trans (optIntervalIntersect_subset_right oiA oiB) hsubB⟩
  · have hge : (boxIntersect a b).length ≤ d := by simp [boxIntersect]; omega
    rw [List.getElem?_eq_none hge] at hii; simp at hii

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
  { buffer := s.orig.buffer
    bounds := s.bounds
    inputCrop := s.inputCrop
    outputCrop := s.outputCrop
    outputSlice := s.outputSlice }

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

def findSanFunc? (ap : AnalyzedPipeline) (fid : FuncId) : Option SanitizedFunc :=
  ap.sanFuncs.find? (fun sf => sf.orig.id == fid)

def findScope? (ap : AnalyzedPipeline) (r : LoopRef) : Option ScopeAnalysis :=
  ap.scopes.find? (fun sa => sa.ref == r)

def findNode? (ap : AnalyzedPipeline) (sym : Var) : Option BufferNode :=
  ap.nodes.find? (fun n => n.sym == sym)

/-- Lookup the symbolic bounds of buffer `sym` at scope `r` (`0` = root). -/
def scopeBoundsAt (ap : AnalyzedPipeline) (r : LoopRef) (sym : Var) : Option BoxExpr :=
  if r == 0 then getBoxAssoc ap.rootBounds sym
  else (ap.findScope? r).bind (fun sa => getBoxAssoc sa.bounds sym)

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
    let copyPtsOk := sInps.all fun sinp =>
      sinp.bounds.all fun iv =>
        match iv.min, iv.max with
        | some e₁, some e₂ => exprBeq e₁ e₂ && isCopyPointExpr e₁
        | _, _ => false
    if !copyPtsOk then
      .error (.unsupportedFeature "copy func bounds must be pure integer point expressions")
    else
      if isPadded then
        let padSrcRankOk := match sInps with
          | [srcInp, _] =>
            match spec.findBuffer? srcInp.orig.buffer with
            | some sb => srcInp.bounds.length == sb.dims.length
            | none => false
          | _ => false
        if !padSrcRankOk then
          .error (.unsupportedFeature "padded copy source bounds rank must match source buffer rank")
        else
          .ok ({ orig := f, inputs := sInps, scalars := [], scalarVars := [], extCover? := none }, san₁)
      else
        match f.outputs with
        | [o] =>
          if o.buffer ∈ spec.outputs then
            let extSrcRankOk := sInps.all fun sinp =>
              match spec.findBuffer? sinp.orig.buffer with
              | some ib => sinp.bounds.length == ib.dims.length
              | none => false
            if !extSrcRankOk then
              .error (.unsupportedFeature "external output copy source bounds rank must match source buffer rank")
            else
              match spec.findBuffer? o.buffer with
              | some db =>
                match classifyExtOutputCopy o db.dims.length (sInps.map SanitizedFuncInput.toFuncInput) with
                | some cov =>
                  .ok ({ orig := f, inputs := sInps, scalars := [], scalarVars := [], extCover? := some cov }, san₁)
                | none => .error (.unsupportedFeature "unsupported external output copy pattern")
              | none => .error (.invalidGraph "missing external output buffer")
          else
            .ok ({ orig := f, inputs := sInps, scalars := [], scalarVars := [], extCover? := none }, san₁)
        | _ => .error (.invalidGraph "copy func must have exactly 1 output")

/-- Sanitize a list of `Func`s sequentially. -/
def sanitizeFuncs (spec : PipelineSpec) (san : Sanitizer) :
    List Func → Except BuildError (List SanitizedFunc × Sanitizer)
  | [] => .ok ([], san)
  | f :: rest => do
    let (sf, san₁) ← sanitizeFuncRaw spec san f
    let (rs, san₂) ← sanitizeFuncs spec san₁ rest
    .ok (sf :: rs, san₂)

/-- Sanitize external output `[bufMin v d, bufMax v d]` boxes. -/
def sanitizeExtOutputBoxes (spec : PipelineSpec) (san : Sanitizer) :
    List Var → Except BuildError (List (Var × BoxExpr) × Sanitizer)
  | [] => .ok ([], san)
  | v :: rest => do
    let bExpr ← match spec.findBuffer? v with
      | some b => .ok b
      | none => .error (.invalidGraph s!"missing external output buffer {v.id}")
    let rawBox : BoxExpr := (List.range bExpr.dims.length).map fun d =>
      IntervalExpr.bounds (.bufMin v d) (.bufMax v d)
    let (sanBox, san₁) ← sanitizeBox san [] rawBox
    let (restBoxes, san₂) ← sanitizeExtOutputBoxes spec san₁ rest
    .ok ((v, sanBox) :: restBoxes, san₂)

/-- Sanitize all `LoopNode` `(step, maxWorkers)` pairs in order `r = 1 .. loops.length`. -/
def sanitizeLoopNodes (san : Sanitizer) :
    List LoopNode → Except BuildError (List (Expr × Expr) × Sanitizer)
  | [] => .ok ([], san)
  | node :: rest => do
    let (step', san₁) ← sanitizeExpr san [] node.step
    let (mw', san₂) ← sanitizeExpr san₁ [] node.maxWorkers
    let (rest', san₃) ← sanitizeLoopNodes san₂ rest
    .ok ((step', mw') :: rest', san₃)

/-- Validate internal buffers have default dims and sanitize their `elemSize`s. -/
def sanitizeInternalElemSizes (spec : PipelineSpec) (san : Sanitizer) :
    List BufferExpr → Except BuildError (List (Var × Expr) × Sanitizer)
  | [] => .ok ([], san)
  | b :: rest => do
    if b.sym ∈ spec.inputs || b.sym ∈ spec.outputs then
      let (rest', san₁) ← sanitizeInternalElemSizes spec san rest
      .ok (rest', san₁)
    else
      match b.constant with
      | some cb =>
        if b.dims.length != cb.dims.length then
          .error (.invalidGraph "constant buffer rank mismatch")
        else
          let (rest', san₁) ← sanitizeInternalElemSizes spec san rest
          .ok (rest', san₁)
      | none =>
        let allDefault := (b.dims.zipIdx).all fun (de, d) => isDefaultDimExpr b.sym d de
        if !allDefault then
          .error (.unsupportedFeature s!"non-default internal buffer bounds/stride/foldFactor on buffer {b.sym.id}")
        else do
          let (sz', san₁) ← sanitizeExpr san [] b.elemSize
          let (rest', san₂) ← sanitizeInternalElemSizes spec san₁ rest
          .ok ((b.sym, sz') :: rest', san₂)

/-- Allocate fresh root `let` variables hoisting every `.call` func's sanitized scalars. -/
def allocateHoistedScalars (nextId : Nat) :
    List SanitizedFunc → (List SanitizedFunc × List (Var × Expr) × Nat)
  | [] => ([], [], nextId)
  | sf :: rest =>
    match sf.orig.kind with
    | .call _ _ _ =>
      let svs : List (Var × Expr) :=
        (sf.scalars.zipIdx).map fun (e, k) => (⟨nextId + k⟩, e)
      let nextId₁ := nextId + sf.scalars.length
      let sf' := { sf with scalarVars := svs }
      let (rest', allRest, nextId₂) := allocateHoistedScalars nextId₁ rest
      (sf' :: rest', svs ++ allRest, nextId₂)
    | .copy _ _ =>
      let (rest', allRest, nextId₂) := allocateHoistedScalars nextId rest
      (sf :: rest', allRest, nextId₂)

/-- Initialize constant buffer bounds into `rBounds`. -/
def initConstRootBounds (buffers : List BufferExpr) (init : List (Var × BoxExpr)) :
    List (Var × BoxExpr) :=
  buffers.foldl (fun acc b =>
    match b.constant with
    | some cb =>
      let cbBox : BoxExpr := cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩
      setBoxAssoc acc b.sym cbBox
    | none => acc) init

/-- Finalize root bounds for external inputs, constant buffers, and any unproduced buffers. -/
def finalizeRootBounds (spec : PipelineSpec)
    (rBounds rReqBounds : List (Var × BoxExpr)) :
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
      | none => (setBoxAssoc rb b.sym (List.replicate b.dims.length emptyIntervalExpr), rq))
    (rBounds, rReqBounds)

/-- Propagate root bounds across a single `FuncId` (finalizing its internal outputs, then
    accumulating required demand on its inputs and padded-copy pad buffer). -/
def rootPropagateFunc (spec : PipelineSpec) (sanFuncs : List SanitizedFunc)
    (state : List (Var × BoxExpr) × List (Var × BoxExpr)) (fid : FuncId) :
    Except BuildError (List (Var × BoxExpr) × List (Var × BoxExpr)) := do
  let (rBounds0, rReq0) := state
  let sf ← match sanFuncs.find? (fun x => x.orig.id == fid) with
    | some sf => .ok sf
    | none => .error (.invalidGraph s!"missing sanitized func {fid.id}")
  let rBounds ← sf.orig.outputs.foldlM (fun rb o =>
    if o.buffer ∈ spec.outputs then .ok rb
    else do
      let bExpr ← match spec.findBuffer? o.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing buffer {o.buffer.id}")
      let reqBox := (getBoxAssoc rReq0 o.buffer).getD (List.replicate bExpr.dims.length emptyIntervalExpr)
      if reqBox.length != bExpr.dims.length || !isBoundedBox reqBox then
        .error (.unsupportedFeature s!"unbounded internal buffer {o.buffer.id}")
      else
        .ok (setBoxAssoc rb o.buffer reqBox)) rBounds0
  let outBoxes ← sf.orig.outputs.mapM fun o =>
    match getBoxAssoc rBounds o.buffer with
    | some ob => .ok ob
    | none => .error (.invalidGraph s!"missing root bounds for output {o.buffer.id}")
  let fSan := sf.toFunc
  let isUnpaddedExtCopy := match sf.orig.kind, sf.orig.outputs with
    | .copy _ false, [o] => o.buffer ∈ spec.outputs
    | _, _ => false
  let rReq1 ← sf.inputs.foldlM (fun rq sinp => do
    let inBuf ← match spec.findBuffer? sinp.orig.buffer with
      | some b => .ok b
      | none => .error (.invalidGraph s!"missing input buffer {sinp.orig.buffer.id}")
    let rawIn := computeInputBounds fSan sinp.toFuncInput outBoxes
    let paddedIn := padBoxEmpty inBuf.dims.length rawIn
    if !(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone then
      if rawIn.length != inBuf.dims.length || !isBoundedBox rawIn then
        .error (.unsupportedFeature s!"unbounded internal buffer {inBuf.sym.id}")
      else
        .ok (unionBoxAssoc rq inBuf.sym rawIn)
    else
      if isUnpaddedExtCopy && (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) then
        .error (.unsupportedFeature s!"unbounded external/constant source on external output copy {inBuf.sym.id}")
      else
        .ok (unionBoxAssoc rq inBuf.sym paddedIn)) rReq0
  -- For padded copies, also demand `outBox.take padBuf.dims.length` on `padInp` (`sf.inputs[1]`).
  let rReq2 ← match sf.orig.kind, sf.inputs, outBoxes with
    | .copy _ true, [_, padInp], [ob] => do
      let padBuf ← match spec.findBuffer? padInp.orig.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing pad buffer {padInp.orig.buffer.id}")
      let padDemand := ob.take padBuf.dims.length
      if padDemand.length != padBuf.dims.length || !isBoundedBox padDemand then
        .error (.unsupportedFeature s!"unbounded pad buffer demand {padBuf.sym.id}")
      else
        .ok (unionBoxAssoc rReq1 padBuf.sym padDemand)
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
    | some sf => .ok sf
    | none => .error (.invalidGraph s!"missing sanitized func {fid.id}")
  let curBounds ← sf.orig.outputs.foldlM (fun cb o =>
    let isTiledHere := crops.any (fun p => p.1 == o.buffer)
    if (o.buffer ∈ spec.outputs) || isTiledHere then .ok cb
    else do
      let bExpr ← match spec.findBuffer? o.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing buffer {o.buffer.id}")
      let pb ← match getBoxAssoc parentBounds o.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing parent bounds for internal buffer {o.buffer.id}")
      let reqBox := match getBoxAssoc reqInL0 o.buffer with
        | some rb => boxIntersect rb pb
        | none => List.replicate bExpr.dims.length emptyIntervalExpr
      if reqBox.length != bExpr.dims.length || !isBoundedBox reqBox then
        .error (.unsupportedFeature s!"unbounded internal buffer {o.buffer.id} inside loop {r}")
      else
        .ok (setBoxAssoc cb o.buffer reqBox)) curBounds0
  let outBoxes ← sf.orig.outputs.mapM fun o =>
    match getBoxAssoc curBounds o.buffer with
    | some ob => .ok ob
    | none => .error (.invalidGraph s!"missing loop bounds for output {o.buffer.id}")
  let fSan := sf.toFunc
  let reqInL1 ← sf.inputs.foldlM (fun rq sinp => do
    let inBuf ← match spec.findBuffer? sinp.orig.buffer with
      | some b => .ok b
      | none => .error (.invalidGraph s!"missing input buffer {sinp.orig.buffer.id}")
    if !(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone then
      let rawIn := computeInputBounds fSan sinp.toFuncInput outBoxes
      if rawIn.length != inBuf.dims.length || !isBoundedBox rawIn then
        .error (.unsupportedFeature s!"unbounded internal buffer {inBuf.sym.id} inside loop {r}")
      else
        .ok (unionBoxAssoc rq inBuf.sym rawIn)
    else
      .ok rq) reqInL0
  let reqInL2 ← match sf.orig.kind, sf.inputs, outBoxes with
    | .copy _ true, [_, padInp], [ob] => do
      let padBuf ← match spec.findBuffer? padInp.orig.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing pad buffer {padInp.orig.buffer.id}")
      if !(padBuf.sym ∈ spec.inputs) && padBuf.constant.isNone then
        let padDemand := ob.take padBuf.dims.length
        if padDemand.length != padBuf.dims.length || !isBoundedBox padDemand then
          .error (.unsupportedFeature s!"unbounded pad buffer demand {padBuf.sym.id} inside loop {r}")
        else
          .ok (unionBoxAssoc reqInL1 padBuf.sym padDemand)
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
    let pb ← match getBoxAssoc parentBounds buf with
      | some b => .ok b
      | none => .error (.invalidGraph s!"missing parent bounds for tiled buffer {buf.id}")
    let piv ← match pb[dim]? with
      | some iv => .ok iv
      | none => .error (.invalidSchedule s!"tiled dim {dim} out of range for buffer {buf.id}")
    if !isBoundedInterval piv then
      .error (.unsupportedFeature s!"unbounded loop dimension on buffer {buf.id}")
    else
      .ok (match acc? with
        | none => some piv
        | some acc => some (emptyAwareIntervalUnion acc piv))) none
  let loopBounds ← match lBounds? with
    | some lb => .ok lb
    | none => .error (.invalidSchedule "empty loopCrops for non-root loop")

  -- 2. Tile interval `[lv, lv + step - 1]`.
  let tile : IntervalExpr :=
    ⟨some (.var lv), some (.sub (.add (.var lv) step) (.const 1))⟩

  -- 3. Initialize `curBounds` from `parentBounds` and intersect `loopCrops r` dims with `tile`.
  let curBounds0 ← crops.foldlM (fun cb (buf, dim) => do
    let pb ← match getBoxAssoc cb buf with
      | some b => .ok b
      | none => .error (.invalidGraph s!"missing parent bounds for tiled buffer {buf.id}")
    let piv ← match pb[dim]? with
      | some iv => .ok iv
      | none => .error (.invalidSchedule s!"tiled dim {dim} out of range for buffer {buf.id}")
    let croppedIv := IntervalExpr.intersect piv tile
    .ok (setBoxAssoc cb buf (pb.set dim croppedIv))) parentBounds

  -- 4. Propagate bounds over `sched.loopFuncs r` (consumers first, producers last).
  let (curBounds, _) ← (sched.loopFuncs r).foldlM
    (loopPropagateFunc spec sanFuncs r crops parentBounds) (curBounds0, [])

  .ok {
    ref := r
    loopVar := lv
    step := step
    maxWorkers := mw
    loopBounds := loopBounds
    bounds := curBounds
  }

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
      else
        match scopes.find? (fun sa => sa.ref == par) with
        | some sa => .ok sa.bounds
        | none => .error (.invalidSchedule s!"parent loop {par} not analyzed before child {r}")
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
        match getBoxAssoc rootBounds b.sym with
        | some rb => .ok rb
        | none => .error (.invalidGraph s!"missing root bounds for buffer {b.sym.id}")
      else
        match (scopes.find? (fun sa => sa.ref == sAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym) with
        | some sb => .ok sb
        | none => .error (.invalidGraph s!"missing scope bounds for buffer {b.sym.id} at {sAt}")
    let elemSz : Expr :=
      match b.constant with
      | some cb => .const cb.elemSize
      | none =>
        match elemSizes.find? (fun p => p.1 == b.sym) with
        | some (_, e) => e
        | none => b.elemSize
    let needsUnc :=
      if isIn || isOut || isConst then false
      else
        match spec.findProducer? b.sym with
        | some f => sched.computeAt f.id != sAt
        | none => false
    let (uncSym?, nextId') :=
      if needsUnc then (some ⟨nextId⟩, nextId + 1)
      else (none, nextId)
    let node : BufferNode := {
      sym := b.sym
      expr := b
      elemSize := elemSz
      isInput := isIn
      isOutput := isOut
      isConstant := isConst
      storeAt := sAt
      allocBounds := allocB
      needsUncropped := needsUnc
      uncroppedSym := uncSym?
    }
    let (restNodes, finalId) ← buildBufferNodesAux spec sched rootBounds scopes elemSizes nextId' rest
    .ok (node :: restNodes, finalId)

def buildBufferNodes (spec : PipelineSpec) (sched : ResolvedSchedule)
    (rootBounds : List (Var × BoxExpr)) (scopes : List ScopeAnalysis)
    (elemSizes : List (Var × Expr)) (startVarId : Nat) :
    Except BuildError (List BufferNode × Nat) :=
  buildBufferNodesAux spec sched rootBounds scopes elemSizes startVarId spec.buffers

/-- Full Stage 2 entry point: sanitize all user expressions, propagate bounds across all scopes,
    and build buffer nodes. -/
def analyzePipeline (spec : PipelineSpec) (sched : ResolvedSchedule) :
    Except BuildError AnalyzedPipeline := do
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
          boxHasNoBufSyms bufSyms sinp.bounds &&
          boxHasNoBufSyms bufSyms sinp.inputCrop &&
          boxHasNoBufSyms bufSyms sinp.outputCrop &&
          optExprListHasNoBufSyms bufSyms sinp.outputSlice) &&
        exprListHasNoBufSyms bufSyms sf.scalars) &&
      sanLoops.all (fun (st, mw) => exprHasNoBufSyms bufSyms st && exprHasNoBufSyms bufSyms mw) &&
      intElemSizes.all (fun (_, sz) => exprHasNoBufSyms bufSyms sz)
    if !noBufOk then
      .error (.invalidGraph "buffer symbol referenced as scalar variable in user expression")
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
        spec := spec
        resolved := sched
        sanitizer := san3
        sanFuncs := sanFuncs
        hoistedScalars := hoistedScalars
        rootBounds := rootBounds
        rootReqBounds := rootReqBounds
        scopes := scopes
        nodes := nodes
        constants := constants
        nextVarId := nextId2
      }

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
      ∃ env', evalLetExprBindings fnEnv td env st ls = .ok (env', st) by
    exact this san.replacements rootEnv
      (fun p hp => ⟨(hwf.repl_bounds p hp).1, hTotal p hp⟩) hExtBuf
  intro ls
  induction ls with
  | nil => intro env _ _; exact ⟨env, by simp [evalLetExprBindings]⟩
  | cons p rest ih =>
    intro env hls hbuf
    rcases p with ⟨pv, pe⟩
    obtain ⟨hpGe, hpTot⟩ := hls (pv, pe) List.mem_cons_self
    have hEvalPe : ∃ val, evalExpr fnEnv td env st pe = .ok (val, st) := by
      cases pe with
      | bufField sym fld =>
        simp only [isTotalSanReplacement, decide_eq_true_eq] at hpTot
        obtain ⟨b, hb⟩ := hbuf sym hpTot
        exact ⟨.int (evalBufField b fld), by simp [evalExpr, hb]⟩
      | intrinsic fn args =>
        cases fn with
        | bufferSizeBytes =>
          cases args with
          | cons hd tl =>
            cases hd with
            | some a =>
              cases a with
              | var sym =>
                cases tl with
                | nil =>
                  simp only [isTotalSanReplacement, decide_eq_true_eq] at hpTot
                  obtain ⟨b, hb⟩ := hbuf sym hpTot
                  exact ⟨.int b.sizeBytes, by simp [evalExpr, hb]⟩
                | cons _ _ => simp [isTotalSanReplacement] at hpTot
              | _ => simp [isTotalSanReplacement] at hpTot
            | none => simp [isTotalSanReplacement] at hpTot
          | nil => simp [isTotalSanReplacement] at hpTot
        | validateBuffer =>
          cases args with
          | cons hd tl =>
            cases hd with
            | some a =>
              cases a with
              | var sym =>
                cases tl with
                | nil =>
                  simp only [isTotalSanReplacement, decide_eq_true_eq] at hpTot
                  obtain ⟨b, hb⟩ := hbuf sym hpTot
                  exact ⟨.int (ofBool b.validate), by simp [evalExpr, hb]⟩
                | cons _ _ => simp [isTotalSanReplacement] at hpTot
              | _ => simp [isTotalSanReplacement] at hpTot
            | none => simp [isTotalSanReplacement] at hpTot
          | nil => simp [isTotalSanReplacement] at hpTot
        | _ => simp [isTotalSanReplacement] at hpTot
      | _ => simp [isTotalSanReplacement] at hpTot
    obtain ⟨val, hval⟩ := hEvalPe
    have hbuf' : ∀ v ∈ san.externalSyms, ∃ b, (env.set pv val).lookupBuf v = some b := by
      intro v hv
      have hvLt := hwf.ext_lt v hv
      dsimp only at hpGe
      have hne : v ≠ pv := fun heq => by rw [heq] at hvLt; omega
      obtain ⟨b, hb⟩ := hbuf v hv
      exact ⟨b, by unfold Env.lookupBuf at hb ⊢; rw [Env.set_ne env val hne]; exact hb⟩
    obtain ⟨env', henv'⟩ := ih (env.set pv val)
      (fun q hq => hls q (List.mem_cons_of_mem _ hq)) hbuf'
    exact ⟨env', by simp only [evalLetExprBindings, bind, Except.bind, hval, henv']⟩

/-- Variable-bound predicate for expressions valid at scope `r` (`0` = root):
    every variable is either a user var (`< baseVarId`), an ancestor loop's induction var,
    or a sanitizer replacement (`∈ [sched.nextVarId, san.nextVarId)`), and NEVER any buffer
    symbol declared in `spec.buffers` (including external inputs/outputs, internal buffers,
    and constant buffers). -/
def OkVarAtScope (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer)
    (r : LoopRef) (v : Var) : Prop :=
  v.id < san.nextVarId ∧
  v ∉ spec.buffers.map (·.sym) ∧
  (v.id < sched.baseVarId ∨
    (∃ anc, 1 ≤ anc ∧ anc < spec.loops.size ∧ spec.loops.Ancestor anc r ∧ v = sched.loopVar anc) ∨
    sched.nextVarId ≤ v.id)

theorem okVarAtScope_mono {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {r₁ r₂ : LoopRef} (hAnc : spec.loops.Ancestor r₁ r₂) {v : Var}
    (hv : OkVarAtScope spec sched san r₁ v) :
    OkVarAtScope spec sched san r₂ v := by
  refine ⟨hv.1, hv.2.1, ?_⟩
  rcases hv.2.2 with h1 | ⟨anc, ha1, haLt, haAnc, hEq⟩ | h3
  · exact Or.inl h1
  · exact Or.inr (Or.inl ⟨anc, ha1, haLt, LoopNest.Ancestor.trans haAnc hAnc, hEq⟩)
  · exact Or.inr (Or.inr h3)

theorem okVarAtScope_of_sanitized {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId) {r : LoopRef} {v : Var}
    (hLt : v.id < san.nextVarId) (hNotBuf : v ∉ spec.buffers.map (·.sym))
    (hSrc : v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san.replacements) :
    OkVarAtScope spec sched san r v := by
  refine ⟨hLt, hNotBuf, ?_⟩
  rcases hSrc with hUser | ⟨rhs, hmem⟩
  · exact Or.inl hUser
  · exact Or.inr (Or.inr (hInit ▸ (hwf.repl_bounds (v, rhs) hmem).1))

theorem okVarAtScope_loopVar {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size) :
    OkVarAtScope spec sched san r (sched.loopVar r) := by
  have hfr := resolved_loopVars_fresh hv hr1 hrLt
  refine ⟨Nat.lt_of_lt_of_le hfr.2 (hInit ▸ hwf.init_le), ?_,
    Or.inr (Or.inl ⟨r, hr1, hrLt, LoopNest.Ancestor.refl r, rfl⟩)⟩
  intro hmem
  obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp hmem
  have hbLe : b.sym.id ≤ specMaxVarId spec := by
    have h1 := mem_buffers_le_specMaxVarId hbMem
    unfold bufferExprMaxVarId at h1
    exact Nat.le_trans (Nat.le_max_left _ _) h1
  rw [hbSym] at hbLe
  rw [hv.baseVarId_eq] at hfr
  omega

theorem okVarAtScope_not_ext {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    (hv : ResolvedValid spec sched) (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    {r : LoopRef} {v : Var} (hok : OkVarAtScope spec sched san r v) :
    v ∉ san.externalSyms := by
  rw [hExt]
  intro hmem
  have hNotBuf := hok.2.1
  rcases List.mem_append.mp hmem with hIn | hOut
  · obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hIn
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact hNotBuf (List.mem_map.mpr ⟨b, hbMem.1, hbMem.2⟩)
  · obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hOut
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact hNotBuf (List.mem_map.mpr ⟨b, hbMem.1, hbMem.2⟩)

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
        evalPureInterval fnEnv curEnv a = evalPureInterval fnEnv rootEnv b
  | [], ys, _, _, _, _, h0, d, a, b, _, hgb => by simp at hgb
  | x :: rest, ys, hwf, hExtFull, hSound, hxVars, h0, d, a, b, hga, hgb => by
    simp only [sanitizeBox, bind, Except.bind] at h0
    cases h1 : sanitizeInterval san locals x with | error _ => simp [h1] at h0 | ok p1 =>
    rcases p1 with ⟨x', sM⟩; simp only [h1] at h0
    cases h2 : sanitizeBox sM locals rest with | error _ => simp [h2] at h0 | ok p2 =>
    rcases p2 with ⟨rest', sE⟩
    simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h0; rcases h0 with ⟨rfl, rfl⟩
    obtain ⟨hxMin, hxMax⟩ := hxVars x List.mem_cons_self
    obtain ⟨hwfM, hextM, _, _⟩ := sanitizeInterval_props hwf hxMin hxMax h1
    obtain ⟨_, hextE, _, _⟩ := sanitizeBox_props hwfM (fun j hj => by
      obtain ⟨jm, jM⟩ := hxVars j (List.mem_cons_of_mem _ hj)
      exact ⟨fun e he v hvm => hextM.init_eq ▸ jm e he v hvm,
             fun e he v hvm => hextM.init_eq ▸ jM e he v hvm⟩) h2
    cases d with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hga hgb; subst hga; subst hgb
      have hEv := sanitizeInterval_evalPureInterval_eq hwf (hextE.trans hExtFull) hSound hxMin hxMax h1
      simp only [sanitizeInterval, bind, Except.bind] at h1
      cases hm : sanitizeOptExpr san locals x.min with | error _ => simp [hm] at h1 | ok pm =>
      rcases pm with ⟨lo'?, sm⟩; simp only [hm] at h1
      cases hM : sanitizeOptExpr sm locals x.max with | error _ => simp [hM] at h1 | ok pM =>
      rcases pM with ⟨hi'?, sM'⟩
      simp only [hM, Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩
      have hOptShape : ∀ {sX sY : Sanitizer} {o o' : Option Expr},
          sanitizeOptExpr sX locals o = .ok (o', sY) → o'.isSome = o.isSome := by
        intro sX sY o o' ho
        cases o with
        | none => simp [sanitizeOptExpr] at ho; rw [← ho.1]
        | some e =>
          simp only [sanitizeOptExpr, bind, Except.bind] at ho
          cases he : sanitizeExpr sX locals e with | error _ => simp [he] at ho | ok pe =>
          rcases pe with ⟨e', sE'⟩; simp [he] at ho; rw [← ho.1]; rfl
      exact ⟨hOptShape hm, hOptShape hM, hEv⟩
    | succ d' =>
      simp only [List.getElem?_cons_succ] at hga hgb
      exact sanitizeBox_getElem?_eval_eq hwfM hExtFull hSound (fun j hj => by
        obtain ⟨jm, jM⟩ := hxVars j (List.mem_cons_of_mem _ hj)
        exact ⟨fun e he v hvm => hextM.init_eq ▸ jm e he v hvm,
               fun e he v hvm => hextM.init_eq ▸ jM e he v hvm⟩) h2 d' a b hga hgb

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
  have hfLe : funcMaxVarId f ≤ specMaxVarId spec := mem_funcs_le_specMaxVarId hf
  have hBaseLe : sched.baseVarId ≤ san.initVarId := by
    rw [hInit, hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
  have hSpecLtInit : ∀ n, n ≤ specMaxVarId spec → n < san.initVarId := by
    intro n hn; rw [hInit, hv.nextVarId_eq]; unfold LoopNest.size; omega
  have hSpecLtBase : ∀ n, n ≤ specMaxVarId spec → n < sched.baseVarId := by
    intro n hn; rw [hv.baseVarId_eq]; omega
  -- Helper lifting `sanitizeBox` to `exprHasNoBufField` + `v.id < sched.baseVarId ∨ repl`.
  have hBoxExtra : ∀ {s₀ s₁ : Sanitizer} {locs : List Var} {box box' : BoxExpr},
      s₀.WellFormed → s₀.initVarId = sched.nextVarId →
      (∀ iv ∈ box,
        (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) ∧
        (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId)) →
      sanitizeBox s₀ locs box = .ok (box', s₁) →
      s₁.WellFormed ∧ s₀.Extends s₁ ∧ box'.length = box.length ∧
      (∀ iv ∈ box,
        (∀ e, iv.min = some e → isPureExpr e = true) ∧
        (∀ e, iv.max = some e → isPureExpr e = true)) ∧
      (∀ iv' ∈ box',
        (∀ e', iv'.min = some e' → isPureExpr e' = true ∧ exprHasNoBufField e' = true ∧
          ∀ v, exprMentionsVar v e' = true → v.id < s₁.nextVarId ∧ v ∉ s₀.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ s₁.replacements)) ∧
        (∀ e', iv'.max = some e' → isPureExpr e' = true ∧ exprHasNoBufField e' = true ∧
          ∀ v, exprMentionsVar v e' = true → v.id < s₁.nextVarId ∧ v ∉ s₀.externalSyms ∧
            (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ s₁.replacements))) := by
    intro s₀ s₁ locs box box' hwf0 hinit0 hVars hb
    induction box generalizing s₀ box' with
    | nil =>
      simp only [sanitizeBox, Except.ok.injEq, Prod.mk.injEq] at hb
      rcases hb with ⟨rfl, rfl⟩
      exact ⟨hwf0, Sanitizer.Extends.refl _, rfl, by simp, by simp⟩
    | cons iv rest ih =>
      simp only [sanitizeBox, bind, Except.bind] at hb
      cases h1 : sanitizeInterval s₀ locs iv with | error _ => simp [h1] at hb | ok p₁ =>
      rcases p₁ with ⟨iv', sa⟩; simp only [h1] at hb
      cases h2 : sanitizeBox sa locs rest with | error _ => simp [h2] at hb | ok p₂ =>
      rcases p₂ with ⟨rest', sb⟩
      simp only [h2, Except.ok.injEq, Prod.mk.injEq] at hb; rcases hb with ⟨rfl, rfl⟩
      have hBaseLe0 : sched.baseVarId ≤ s₀.initVarId := by
        rw [hinit0, hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
      obtain ⟨hMinV, hMaxV⟩ := hVars iv List.mem_cons_self
      -- Analyze `sanitizeInterval`
      simp only [sanitizeInterval, bind, Except.bind] at h1
      cases hm : sanitizeOptExpr s₀ locs iv.min with | error _ => simp [hm] at h1 | ok pm =>
      rcases pm with ⟨lo'?, sm⟩; simp only [hm] at h1
      cases hM : sanitizeOptExpr sm locs iv.max with | error _ => simp [hM] at h1 | ok pM =>
      rcases pM with ⟨hi'?, sM⟩
      simp only [hM, Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩
      have hOpt : ∀ {sx sy : Sanitizer} {o o' : Option Expr},
          sx.WellFormed → sx.initVarId = sched.nextVarId →
          (∀ e, o = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) →
          sanitizeOptExpr sx locs o = .ok (o', sy) →
          sy.WellFormed ∧ sx.Extends sy ∧
          (∀ e, o = some e → isPureExpr e = true) ∧
          (∀ e', o' = some e' → isPureExpr e' = true ∧ exprHasNoBufField e' = true ∧
            ∀ v, exprMentionsVar v e' = true → v.id < sy.nextVarId ∧ v ∉ sx.externalSyms ∧
              (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ sy.replacements)) := by
        intro sx sy o o' hwfX hinitX hoV ho
        cases o with
        | none =>
          simp only [sanitizeOptExpr, Except.ok.injEq, Prod.mk.injEq] at ho
          rcases ho with ⟨rfl, rfl⟩; exact ⟨hwfX, Sanitizer.Extends.refl _, by simp, by simp⟩
        | some e =>
          simp only [sanitizeOptExpr, bind, Except.bind] at ho
          cases he : sanitizeExpr sx locs e with | error _ => simp [he] at ho | ok pe =>
          rcases pe with ⟨e', sy'⟩
          simp only [he, Except.ok.injEq, Prod.mk.injEq] at ho; rcases ho with ⟨rfl, rfl⟩
          have hBL : sched.baseVarId ≤ sx.initVarId := by
            rw [hinitX, hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
          obtain ⟨hwfY, hextY, hpOrig, hp', hvarsY⟩ :=
            sanitizeExpr_props e hwfX (fun v hvm => Nat.lt_of_lt_of_le (hoV e rfl v hvm) hBL) he
          refine ⟨hwfY, hextY, fun e0 he0 => by simp at he0; subst he0; exact hpOrig, fun e'' he'' => ?_⟩
          simp only [Option.some.injEq] at he''; subst he''
          refine ⟨hp', sanitizeExpr_noBufField e he, fun v hvm => ?_⟩
          obtain ⟨hLt, hNe, hSrc⟩ := hvarsY v hvm
          refine ⟨hLt, hNe, ?_⟩
          rcases hSrc with ⟨_, hmOrig⟩ | ⟨r, hr⟩
          · exact Or.inl (hoV e rfl v hmOrig)
          · exact Or.inr ⟨r, hr⟩
      obtain ⟨hwfM, hextM, hloOrig, hlo⟩ := hOpt hwf0 hinit0 hMinV hm
      obtain ⟨hwfA, hextA, hhiOrig, hhi⟩ := hOpt hwfM (hextM.init_eq.trans hinit0) hMaxV hM
      have hext1 : s₀.Extends sM := hextM.trans hextA
      obtain ⟨hwfB, hextB, hlenR, hrestOrig, hrestP⟩ := ih hwfA (hext1.init_eq.trans hinit0)
        (fun j hj => hVars j (List.mem_cons_of_mem _ hj)) h2
      refine ⟨hwfB, hext1.trans hextB, by simp [hlenR], fun j hj => ?_, fun j hj => ?_⟩
      · rcases List.mem_cons.mp hj with rfl | hmemR
        · exact ⟨hloOrig, hhiOrig⟩
        · exact hrestOrig j hmemR
      · rcases List.mem_cons.mp hj with rfl | hmemR
        · constructor
          · intro e' he'
            obtain ⟨hp, hnb, hvs⟩ := hlo e' he'
            refine ⟨hp, hnb, fun v hvm => ?_⟩
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt (hextA.trans hextB).next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, (hextA.trans hextB).repl_sub _ hr⟩)⟩
          · intro e' he'
            obtain ⟨hp, hnb, hvs⟩ := hhi e' he'
            refine ⟨hp, hnb, fun v hvm => ?_⟩
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hextB.next_le, hextM.ext_eq ▸ hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hextB.repl_sub _ hr⟩)⟩
        · obtain ⟨h1', h2'⟩ := hrestP j hmemR
          exact ⟨fun e' he' => by
            obtain ⟨hp, hnb, hvs⟩ := h1' e' he'
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨hLt, hext1.ext_eq ▸ hNe, hSrc⟩⟩,
            fun e' he' => by
            obtain ⟨hp, hnb, hvs⟩ := h2' e' he'
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨hLt, hext1.ext_eq ▸ hNe, hSrc⟩⟩⟩
  -- Unpack `sanitizeFuncInput`
  unfold sanitizeFuncInput at h
  simp only [bind, Except.bind] at h
  cases hB : sanitizeBox san outDims inp.bounds with | error _ => simp [hB] at h | ok p₁ =>
  rcases p₁ with ⟨b', san₁⟩; simp only [hB] at h
  cases hIC : sanitizeBox san₁ [] inp.inputCrop with | error _ => simp [hIC] at h | ok p₂ =>
  rcases p₂ with ⟨ic', san₂⟩; simp only [hIC] at h
  cases hOC : sanitizeBox san₂ [] inp.outputCrop with | error _ => simp [hOC] at h | ok p₃ =>
  rcases p₃ with ⟨oc', san₃⟩; simp only [hOC] at h
  cases hOS : sanitizeOptExprList san₃ [] inp.outputSlice with | error _ => simp [hOS] at h | ok p₄ =>
  rcases p₄ with ⟨os', san₄⟩
  simp only [hOS, Except.ok.injEq, Prod.mk.injEq] at h
  rcases h with ⟨rfl, rfl⟩
  have hBVars : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) ∧
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) := by
    intro iv hiv
    obtain ⟨h1, h2⟩ := funcInput_bounds_mentions_le hinp hiv
    exact ⟨fun e he v hv' => hSpecLtBase _ (Nat.le_trans (h1 e he v hv') hfLe),
           fun e he v hv' => hSpecLtBase _ (Nat.le_trans (h2 e he v hv') hfLe)⟩
  have hICVars : ∀ iv ∈ inp.inputCrop,
      (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) ∧
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) := by
    intro iv hiv
    obtain ⟨h1, h2⟩ := funcInput_inputCrop_mentions_le hinp hiv
    exact ⟨fun e he v hv' => hSpecLtBase _ (Nat.le_trans (h1 e he v hv') hfLe),
           fun e he v hv' => hSpecLtBase _ (Nat.le_trans (h2 e he v hv') hfLe)⟩
  have hOCVars : ∀ iv ∈ inp.outputCrop,
      (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) ∧
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < sched.baseVarId) := by
    intro iv hiv
    obtain ⟨h1, h2⟩ := funcInput_outputCrop_mentions_le hinp hiv
    exact ⟨fun e he v hv' => hSpecLtBase _ (Nat.le_trans (h1 e he v hv') hfLe),
           fun e he v hv' => hSpecLtBase _ (Nat.le_trans (h2 e he v hv') hfLe)⟩
  obtain ⟨hwf₁, hext₁, hlenB, _, hBProps⟩ := hBoxExtra hwf hInit hBVars hB
  obtain ⟨hwf₂, hext₂, hlenIC, _, hICProps⟩ := hBoxExtra hwf₁ (hext₁.init_eq.trans hInit) hICVars hIC
  obtain ⟨hwf₃, hext₃, hlenOC, hOCOrigPure, hOCProps⟩ := hBoxExtra hwf₂ ((hext₁.trans hext₂).init_eq.trans hInit) hOCVars hOC
  have hOSVars : ∀ v, exprMentionsVarOptList v inp.outputSlice = true → v.id < san₃.initVarId := by
    intro v hvm
    rw [(hext₁.trans (hext₂.trans hext₃)).init_eq]
    exact hSpecLtInit _ (Nat.le_trans (funcInput_outputSlice_mentions_le hinp hvm) hfLe)
  obtain ⟨hwf₄, hext₄, hpOSOrig, hpOS', hvOS'⟩ := sanitizeOptExprList_props inp.outputSlice hwf₃ hOSVars hOS
  have hExt14 : san₁.Extends san₄ := hext₂.trans (hext₃.trans hext₄)
  have hExt24 : san₂.Extends san₄ := hext₃.trans hext₄
  have hExt04 : san.Extends san₄ := hext₁.trans hExt14
  -- Slice shape preservation
  have hSliceShape : ∀ {sA sB : Sanitizer} {xs ys : List (Option Expr)},
      sanitizeOptExprList sA [] xs = .ok (ys, sB) →
      ys.length = xs.length ∧ ∀ (d : Nat), (ys[d]?.bind id).isSome = (xs[d]?.bind id).isSome := by
    intro sA sB xs
    induction xs generalizing sA with
    | nil =>
      intro ys h0; simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h0
      rcases h0 with ⟨rfl, rfl⟩; exact ⟨rfl, fun _ => rfl⟩
    | cons x rest ih =>
      intro ys h0
      cases x with
      | none =>
        simp only [sanitizeOptExprList, bind, Except.bind] at h0
        cases hr : sanitizeOptExprList sA [] rest with | error _ => simp [hr] at h0 | ok pr =>
        rcases pr with ⟨rest', sR⟩
        simp only [hr, Except.ok.injEq, Prod.mk.injEq] at h0; rcases h0 with ⟨rfl, rfl⟩
        obtain ⟨hl, hs⟩ := ih hr
        refine ⟨by simp [hl], fun d => by cases d with | zero => rfl | succ d' => simpa using hs d'⟩
      | some e =>
        simp only [sanitizeOptExprList, bind, Except.bind] at h0
        cases he : sanitizeExpr sA [] e with | error _ => simp [he] at h0 | ok pe =>
        rcases pe with ⟨e', sE⟩; simp only [he] at h0
        cases hr : sanitizeOptExprList sE [] rest with | error _ => simp [hr] at h0 | ok pr =>
        rcases pr with ⟨rest', sR⟩
        simp only [hr, Except.ok.injEq, Prod.mk.injEq] at h0; rcases h0 with ⟨rfl, rfl⟩
        obtain ⟨hl, hs⟩ := ih hr
        refine ⟨by simp [hl], fun d => by cases d with | zero => rfl | succ d' => simpa using hs d'⟩
  obtain ⟨hlenOS, hShapeOS⟩ := hSliceShape hOS
  refine ⟨hwf₄, hExt04, rfl, hlenB, hlenIC, hlenOC, hlenOS, ?_, ?_, ?_, ?_, hShapeOS, ?_, ?_, ?_⟩
  · intro iv hiv
    obtain ⟨h1, h2⟩ := hBProps iv hiv
    exact ⟨fun e he => by
        obtain ⟨hp, hnb, hvs⟩ := h1 e he
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hExt14.next_le, hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hExt14.repl_sub _ hr⟩)⟩⟩,
      fun e he => by
        obtain ⟨hp, hnb, hvs⟩ := h2 e he
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hExt14.next_le, hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hExt14.repl_sub _ hr⟩)⟩⟩⟩
  · intro iv hiv
    obtain ⟨h1, h2⟩ := hICProps iv hiv
    exact ⟨fun e he => by
        obtain ⟨hp, hnb, hvs⟩ := h1 e he
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hExt24.next_le, hext₁.ext_eq ▸ hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hExt24.repl_sub _ hr⟩)⟩⟩,
      fun e he => by
        obtain ⟨hp, hnb, hvs⟩ := h2 e he
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hExt24.next_le, hext₁.ext_eq ▸ hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hExt24.repl_sub _ hr⟩)⟩⟩⟩
  · intro iv hiv
    obtain ⟨h1, h2⟩ := hOCProps iv hiv
    exact ⟨fun e he => by
        obtain ⟨hp, hnb, hvs⟩ := h1 e he
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hext₄.next_le, (hext₁.trans hext₂).ext_eq ▸ hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₄.repl_sub _ hr⟩)⟩⟩,
      fun e he => by
        obtain ⟨hp, hnb, hvs⟩ := h2 e he
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hext₄.next_le, (hext₁.trans hext₂).ext_eq ▸ hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₄.repl_sub _ hr⟩)⟩⟩⟩
  · refine ⟨hpOS', sanitizeOptExprList_noBufField inp.outputSlice hOS, fun v hvm => ?_⟩
    obtain ⟨hLt, hNe, hSrc⟩ := hvOS' v hvm
    refine ⟨hLt, (hext₁.trans (hext₂.trans hext₃)).ext_eq ▸ hNe, ?_⟩
    rcases hSrc with ⟨_, hmOrig⟩ | ⟨r, hr⟩
    · exact Or.inl (hSpecLtBase _ (Nat.le_trans (funcInput_outputSlice_mentions_le hinp hmOrig) hfLe))
    · exact Or.inr ⟨r, hr⟩
  · intro fnEnv sanFull rootEnv sanEnv curEnv hExtFull hSound
    exact sanitizeBox_evalPureBox_eq hwf (hExt14.trans hExtFull) hSound
      (fun iv hiv => ⟨fun e he v hvm => Nat.lt_of_lt_of_le ((hBVars iv hiv).1 e he v hvm) hBaseLe,
                      fun e he v hvm => Nat.lt_of_lt_of_le ((hBVars iv hiv).2 e he v hvm) hBaseLe⟩) hB
  · intro fnEnv sanFull rootEnv sanEnv curEnv hExtFull hSound
    refine ⟨?_, ?_, ?_, ?_, hpOSOrig, hOCOrigPure⟩
    · exact sanitizeBox_evalPureBox_eq hwf₁ (hExt24.trans hExtFull) hSound
        (fun iv hiv => ⟨fun e he v hvm => hext₁.init_eq ▸ Nat.lt_of_lt_of_le ((hICVars iv hiv).1 e he v hvm) hBaseLe,
                        fun e he v hvm => hext₁.init_eq ▸ Nat.lt_of_lt_of_le ((hICVars iv hiv).2 e he v hvm) hBaseLe⟩) hIC
    · exact sanitizeBox_evalPureBox_eq hwf₂ (hext₄.trans hExtFull) hSound
        (fun iv hiv => ⟨fun e he v hvm => (hext₁.trans hext₂).init_eq ▸ Nat.lt_of_lt_of_le ((hOCVars iv hiv).1 e he v hvm) hBaseLe,
                        fun e he v hvm => (hext₁.trans hext₂).init_eq ▸ Nat.lt_of_lt_of_le ((hOCVars iv hiv).2 e he v hvm) hBaseLe⟩) hOC
    · exact sanitizeOptExprList_eval_eq hwf₃ hExtFull hSound inp.outputSlice hOSVars hOS
    · exact sanitizeBox_getElem?_eval_eq hwf₁ (hExt24.trans hExtFull) hSound
        (fun iv hiv => ⟨fun e he v hvm => hext₁.init_eq ▸ Nat.lt_of_lt_of_le ((hICVars iv hiv).1 e he v hvm) hBaseLe,
                        fun e he v hvm => hext₁.init_eq ▸ Nat.lt_of_lt_of_le ((hICVars iv hiv).2 e he v hvm) hBaseLe⟩) hIC
  · intro fnEnv sanFull rootEnv sanEnv curEnv dimBounds hExtFull hSound hDimLoc d ivS ivO hgetS hgetO
    -- Walk `sanitizeBox` to index `d` and apply `sanitizeExpr_evalExprBounds_eq` on both endpoints.
    suffices ∀ {sA sB : Sanitizer} {xs ys : BoxExpr},
        sA.WellFormed → sB.Extends sanFull → sA.initVarId = san.initVarId → sA.externalSyms = san.externalSyms →
        (∀ iv ∈ xs,
          (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < sA.initVarId) ∧
          (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < sA.initVarId)) →
        sanitizeBox sA outDims xs = .ok (ys, sB) →
        ∀ k a b, ys[k]? = some a → xs[k]? = some b →
          evalIntervalBounds fnEnv curEnv dimBounds a = evalIntervalBounds fnEnv rootEnv dimBounds b by
      exact this hwf (hExt14.trans hExtFull) rfl rfl
        (fun iv hiv => ⟨fun e he v hvm => Nat.lt_of_lt_of_le ((hBVars iv hiv).1 e he v hvm) hBaseLe,
                        fun e he v hvm => Nat.lt_of_lt_of_le ((hBVars iv hiv).2 e he v hvm) hBaseLe⟩)
        hB d ivS ivO hgetS hgetO
    intro sA sB xs
    induction xs generalizing sA with
    | nil => intro ys _ _ _ _ _ h0 k a b _ hget; simp at hget
    | cons x rest ih =>
      intro ys hwfA hExtB hInEq hExEq hxVars h0 k a b hgetY hgetX
      simp only [sanitizeBox, bind, Except.bind] at h0
      cases h1 : sanitizeInterval sA outDims x with | error _ => simp [h1] at h0 | ok p1 =>
      rcases p1 with ⟨x', sM⟩; simp only [h1] at h0
      cases h2 : sanitizeBox sM outDims rest with | error _ => simp [h2] at h0 | ok p2 =>
      rcases p2 with ⟨rest', sE⟩
      simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h0; rcases h0 with ⟨rfl, rfl⟩
      obtain ⟨hxMin, hxMax⟩ := hxVars x List.mem_cons_self
      obtain ⟨hwfM, hextM, _, _⟩ := sanitizeInterval_props hwfA hxMin hxMax h1
      obtain ⟨_, hextE, _, _⟩ := sanitizeBox_props hwfM (fun j hj => by
        obtain ⟨jm, jM⟩ := hxVars j (List.mem_cons_of_mem _ hj)
        exact ⟨fun e he v hvm => hextM.init_eq ▸ jm e he v hvm,
               fun e he v hvm => hextM.init_eq ▸ jM e he v hvm⟩) h2
      cases k with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hgetY hgetX
        subst hgetY; subst hgetX
        simp only [sanitizeInterval, bind, Except.bind] at h1
        cases hm : sanitizeOptExpr sA outDims x.min with | error _ => simp [hm] at h1 | ok pm =>
        rcases pm with ⟨lo'?, sm⟩; simp only [hm] at h1
        cases hM : sanitizeOptExpr sm outDims x.max with | error _ => simp [hM] at h1 | ok pM =>
        rcases pM with ⟨hi'?, sM'⟩
        simp only [hM, Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩
        obtain ⟨hwfm, hextm, _⟩ := sanitizeOptExpr_props hwfA hxMin hm
        obtain ⟨_, hextM', _⟩ := sanitizeOptExpr_props hwfm (fun e he v hvm => hextm.init_eq ▸ hxMax e he v hvm) hM
        have hDimLocA : ∀ v, (dimBounds v).isSome = true → v ∈ outDims ∧ v.id < sA.initVarId ∧ v ∉ sA.externalSyms := by
          intro v hv'; rw [hInEq, hExEq]; exact hDimLoc v hv'
        have hDimLocM : ∀ v, (dimBounds v).isSome = true → v ∈ outDims ∧ v.id < sm.initVarId ∧ v ∉ sm.externalSyms := by
          intro v hv'; rw [hextm.init_eq, hextm.ext_eq]; exact hDimLocA v hv'
        have hMinEq : ∀ e₁ e₂, lo'? = some e₁ → x.min = some e₂ →
            evalExprBounds fnEnv curEnv dimBounds e₁ = evalExprBounds fnEnv rootEnv dimBounds e₂ := by
          intro e₁ e₂ h1' h2'
          rw [h2'] at hm; simp only [sanitizeOptExpr, bind, Except.bind] at hm
          cases he : sanitizeExpr sA outDims e₂ with | error _ => simp [he] at hm | ok pe =>
          rcases pe with ⟨e', sm'⟩; simp only [he, Except.ok.injEq, Prod.mk.injEq] at hm
          rcases hm with ⟨hlo, rfl⟩; rw [h1'] at hlo; simp only [Option.some.injEq] at hlo; subst hlo
          exact sanitizeExpr_evalExprBounds_eq hwfA (hextM'.trans (hextE.trans hExtB)) hSound hDimLocA e₂ (hxMin e₂ h2') he
        have hMaxEq : ∀ e₁ e₂, hi'? = some e₁ → x.max = some e₂ →
            evalExprBounds fnEnv curEnv dimBounds e₁ = evalExprBounds fnEnv rootEnv dimBounds e₂ := by
          intro e₁ e₂ h1' h2'
          rw [h2'] at hM; simp only [sanitizeOptExpr, bind, Except.bind] at hM
          cases he : sanitizeExpr sm outDims e₂ with | error _ => simp [he] at hM | ok pe =>
          rcases pe with ⟨e', sM''⟩; simp only [he, Except.ok.injEq, Prod.mk.injEq] at hM
          rcases hM with ⟨hhi, rfl⟩; rw [h1'] at hhi; simp only [Option.some.injEq] at hhi; subst hhi
          exact sanitizeExpr_evalExprBounds_eq hwfm (hextE.trans hExtB) hSound hDimLocM e₂
            (fun v hvm => hextm.init_eq ▸ hxMax e₂ h2' v hvm) he
        have hLoShape : lo'?.isSome = x.min.isSome := by
          cases hxm : x.min with
          | none => simp [hxm, sanitizeOptExpr] at hm; rw [← hm.1]
          | some e =>
            simp only [hxm, sanitizeOptExpr, bind, Except.bind] at hm
            cases he : sanitizeExpr sA outDims e with | error _ => simp [he] at hm | ok pe =>
            rcases pe with ⟨e', sm'⟩; simp [he] at hm; rw [← hm.1]; rfl
        have hHiShape : hi'?.isSome = x.max.isSome := by
          cases hxM : x.max with
          | none => simp [hxM, sanitizeOptExpr] at hM; rw [← hM.1]
          | some e =>
            simp only [hxM, sanitizeOptExpr, bind, Except.bind] at hM
            cases he : sanitizeExpr sm outDims e with | error _ => simp [he] at hM | ok pe =>
            rcases pe with ⟨e', sM''⟩; simp [he] at hM; rw [← hM.1]; rfl
        unfold evalIntervalBounds
        cases hlo1 : lo'? <;> cases hlo2 : x.min <;> simp [hlo1, hlo2] at hLoShape
        · cases hhi1 : hi'? <;> cases hhi2 : x.max <;> simp [hhi1, hhi2] at hHiShape
          · rfl
          · simp only [bind, Except.bind, hMaxEq _ _ hhi1 hhi2]
        · cases hhi1 : hi'? <;> cases hhi2 : x.max <;> simp [hhi1, hhi2] at hHiShape
          · simp only [bind, Except.bind, hMinEq _ _ hlo1 hlo2]
          · simp only [bind, Except.bind, hMinEq _ _ hlo1 hlo2, hMaxEq _ _ hhi1 hhi2]
      | succ k' =>
        simp only [List.getElem?_cons_succ] at hgetY hgetX
        exact ih hwfM hExtB (hextM.init_eq.trans hInEq) (hextM.ext_eq.trans hExEq)
          (fun j hj => by
            obtain ⟨jm, jM⟩ := hxVars j (List.mem_cons_of_mem _ hj)
            exact ⟨fun e he v hvm => hextM.init_eq ▸ jm e he v hvm,
                   fun e he v hvm => hextM.init_eq ▸ jM e he v hvm⟩) h2 k' a b hgetY hgetX

/-- Strong symbolic box containment at `(fnEnv, env)`: whenever `sup` evaluates cleanly
    to `eSup`, `sub` also evaluates cleanly to `eSub` whose coordinates all lie in `eSup`. -/
def BoxEvalSub (fnEnv : PureExprEnv) (env : Env) (sub sup : BoxExpr) : Prop :=
  ∀ eSup, evalPureBox fnEnv env sup = .ok eSup →
    ∃ eSub, evalPureBox fnEnv env sub = .ok eSub ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eSub c → MathBuf.CoordInOptBox eSup c

/-- Weak symbolic box containment at `(fnEnv, env)` (for possibly unbounded external input boxes). -/
def BoxEvalCovers (fnEnv : PureExprEnv) (env : Env) (sub sup : BoxExpr) : Prop :=
  ∀ eSub eSup, evalPureBox fnEnv env sub = .ok eSub → evalPureBox fnEnv env sup = .ok eSup →
    ∀ c : Coord, MathBuf.CoordInOptBox eSub c → MathBuf.CoordInOptBox eSup c

theorem boxEvalSub_refl (fnEnv : PureExprEnv) (env : Env) (b : BoxExpr) :
    BoxEvalSub fnEnv env b b :=
  fun eB h => ⟨eB, h, fun _ hc => hc⟩

theorem boxEvalSub_trans {fnEnv : PureExprEnv} {env : Env} {a b c : BoxExpr}
    (hab : BoxEvalSub fnEnv env a b) (hbc : BoxEvalSub fnEnv env b c) :
    BoxEvalSub fnEnv env a c := by
  intro eC heC
  obtain ⟨eB, heB, hSubBC⟩ := hbc eC heC
  obtain ⟨eA, heA, hSubAB⟩ := hab eB heB
  exact ⟨eA, heA, fun pt hpt => hSubBC pt (hSubAB pt hpt)⟩

/-- Complete Stage 2 semantic & structural invariant bundle certified for `analyzePipeline`. -/
structure AnalyzedValid (spec : PipelineSpec) (ap : AnalyzedPipeline) : Prop where
  spec_eq : ap.spec = spec
  resolved_valid : ResolvedValid spec ap.resolved
  san_wf : ap.sanitizer.WellFormed
  san_ext : ap.sanitizer.externalSyms = spec.inputs ++ spec.outputs
  san_init : ap.sanitizer.initVarId = ap.resolved.nextVarId
  san_next_le : ap.sanitizer.nextVarId ≤ ap.nextVarId
  san_total : ∀ p ∈ ap.sanitizer.replacements, isTotalSanReplacement ap.sanitizer.externalSyms p.2 = true
  /-- Disjoint ID bands: `san.nextVarId ≤ hoistedScalars < uncroppedSyms < ap.nextVarId`. -/
  hoisted_ids_nodup : (ap.hoistedScalars.map Prod.fst).Nodup
  hoisted_ids_range : ∀ p ∈ ap.hoistedScalars,
    ap.sanitizer.nextVarId ≤ p.1.id ∧ p.1.id < ap.nextVarId ∧
    ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) p.2 ∧
    ∃ sf ∈ ap.sanFuncs, (∃ opId origS attrs, sf.orig.kind = .call opId origS attrs) ∧ p.2 ∈ sf.scalars
  nodes_map : ap.nodes.map (·.sym) = spec.buffers.map (·.sym)
  nodes_nodup : (ap.nodes.map (·.sym)).Nodup
  uncropped_ids_nodup : (ap.nodes.filterMap (·.uncroppedSym)).Nodup
  uncropped_disjoint_hoisted : ∀ n ∈ ap.nodes, ∀ u, n.uncroppedSym = some u →
    ap.sanitizer.nextVarId ≤ u.id ∧ u.id < ap.nextVarId ∧
    ∀ p ∈ ap.hoistedScalars, p.1 ≠ u
  /-- Every `Func` in `spec.funcs` has a matching `SanitizedFunc` in `ap.sanFuncs`. -/
  sanFuncs_nodup : (ap.sanFuncs.map (fun sf => sf.orig.id)).Nodup
  sanFuncs_complete : ∀ f ∈ spec.funcs, ∃ sf, ap.findSanFunc? f.id = some sf ∧ sf.orig = f
  sanFuncs_props : ∀ sf ∈ ap.sanFuncs,
    sf.orig ∈ spec.funcs ∧
    sf.inputs.length = sf.orig.inputs.length ∧
    (∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
      sf.inputs[i]? = some sinp → sf.orig.inputs[i]? = some inp →
      sinp.orig = inp ∧
      sinp.bounds.length = inp.bounds.length ∧
      sinp.inputCrop.length = inp.inputCrop.length ∧
      sinp.outputCrop.length = inp.outputCrop.length ∧
      sinp.outputSlice.length = inp.outputSlice.length ∧
      (∀ (d : Nat), (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome) ∧
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sinp.inputCrop ∧
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sinp.outputCrop ∧
      (isPureExprOptList sinp.outputSlice = true ∧ exprHasNoBufFieldOptList sinp.outputSlice = true ∧
        ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → OkVarAtScope spec ap.resolved ap.sanitizer 0 v) ∧
      (∀ iv ∈ sinp.bounds,
        (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → OkVarAtScope spec ap.resolved ap.sanitizer 0 v) ∧
        (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
          ∀ v, exprMentionsVar v e = true → OkVarAtScope spec ap.resolved ap.sanitizer 0 v)) ∧
      (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
        ap.sanitizer.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
        evalPureBox fnEnv curEnv sinp.bounds = evalPureBox fnEnv rootEnv inp.bounds) ∧
      (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
        ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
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
      (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {dimBounds : Var → Option Interval},
        ap.sanitizer.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
        (∀ v, (dimBounds v).isSome = true →
          v ∈ ((sf.orig.outputs.head?.map (·.dims)).getD []) ∧
          v.id < ap.sanitizer.initVarId ∧ v ∉ ap.sanitizer.externalSyms) →
        ∀ (d : Nat) (ivS ivO : IntervalExpr),
          sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
          evalIntervalBounds fnEnv curEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO)) ∧
    -- Call scalars & hoisted scalar vars:
    (∀ opId origScalars attrs, sf.orig.kind = .call opId origScalars attrs →
      sf.scalars.length = origScalars.length ∧
      sf.scalarVars.length = origScalars.length ∧
      (∀ p ∈ sf.scalarVars, p ∈ ap.hoistedScalars) ∧
      (∀ (k : Nat) (p : Var × Expr) (es : Expr),
        sf.scalarVars[k]? = some p → sf.scalars[k]? = some es → p.2 = es) ∧
      (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
        ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
        sf.scalars.mapM (evalPureInt fnEnv curEnv) = origScalars.mapM (evalPureInt fnEnv rootEnv))) ∧
    -- Copy point expressions, source ranks & extCover:
    (∀ copyOp isPadded, sf.orig.kind = .copy copyOp isPadded →
      (∀ sinp ∈ sf.inputs, ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e ∧ isCopyPointExpr e = true) ∧
      (isPadded = true →
        ∃ srcInp padInp sb, sf.inputs = [srcInp, padInp] ∧
          spec.findBuffer? srcInp.orig.buffer = some sb ∧
          srcInp.bounds.length = sb.dims.length) ∧
      (isPadded = false → ∀ o db, sf.orig.outputs = [o] → o.buffer ∈ spec.outputs →
        spec.findBuffer? o.buffer = some db →
        (∀ sinp ∈ sf.inputs, ∀ ib, spec.findBuffer? sinp.orig.buffer = some ib →
          sinp.bounds.length = ib.dims.length) ∧
        ∃ cov, sf.extCover? = some cov ∧
          classifyExtOutputCopy o db.dims.length (sf.inputs.map SanitizedFuncInput.toFuncInput) = some cov))
  /-- Scope analysis completeness and safety for every `r < spec.loops.size`. -/
  scopes_complete : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∃ sa node, ap.findScope? r = some sa ∧ spec.loops.get? r = some node ∧
      sa.ref = r ∧ sa.loopVar = ap.resolved.loopVar r ∧
      ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sa.step ∧
      ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sa.maxWorkers ∧
      IntervalSafe (OkVarAtScope spec ap.resolved ap.sanitizer (spec.loops.parentOf r)) sa.loopBounds ∧
      isBoundedInterval sa.loopBounds = true ∧
      (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
        ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
        evalPureInt fnEnv curEnv sa.step = evalPureInt fnEnv rootEnv node.step ∧
        evalPureInt fnEnv curEnv sa.maxWorkers = evalPureInt fnEnv rootEnv node.maxWorkers)
  /-- Dense buffer bounds at every scope `r < spec.loops.size` (`0` = root). -/
  scopeBounds_complete : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
    ∃ box, ap.scopeBoundsAt r b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer r) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true)
  /-- Root external output bounds evaluate to the exact runtime output buffer bounds `[min, max]`. -/
  rootBounds_extOut : ∀ v ∈ spec.outputs, ∀ b, spec.findBuffer? v = some b →
    ∃ box, ap.scopeBoundsAt 0 v = some box ∧
      ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {ob : BufferVal},
        ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
        rootEnv.lookupBuf v = some ob →
        evalPureBox fnEnv curEnv box =
          .ok ((List.range b.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max))
  /-- Root constant buffer bounds match `cb.dims`. -/
  rootBounds_const : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb →
    b.dims.length = cb.dims.length ∧
    ap.scopeBoundsAt 0 b.sym = some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩)
  /-- Unconsumed internal buffers have empty root bounds. -/
  rootBounds_unconsumed : ∀ b ∈ spec.buffers,
    b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
    ap.scopeBoundsAt 0 b.sym = some (List.replicate b.dims.length emptyIntervalExpr)
  /-- Root required demand bounds for external inputs and constant buffers. -/
  rootReqBounds_extOrConst : ∀ b ∈ spec.buffers,
    (b.sym ∈ spec.inputs ∨ b.constant.isSome = true) →
    ∃ reqBox, getBoxAssoc ap.rootReqBounds b.sym = some reqBox ∧
      reqBox.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) reqBox ∧
      (b.sym ∈ spec.inputs → ap.scopeBoundsAt 0 b.sym = some reqBox)
  /-- Root bounds cover every consumer func's internal `computeInputBounds` and internal padded-copy
      pad demand (with converse evaluation), and every unpadded external-output copy has bounded `rawIn`. -/
  rootBounds_covers_inputs : ∀ sf ∈ ap.sanFuncs,
    ∀ outBoxes, sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
      (∀ sinp ∈ sf.inputs, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
        (inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
          rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
          ∀ rootInBox, ap.scopeBoundsAt 0 inBuf.sym = some rootInBox →
            ∀ fnEnv env, BoxEvalSub fnEnv env rawIn rootInBox) ∧
        (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
          o.buffer ∈ spec.outputs →
          rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true)) ∧
      (∀ copyOp o ob padInp padBuf,
        sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
        sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf →
        padBuf.sym ∉ spec.inputs → padBuf.constant.isNone = true →
        ∀ rootPadBox, ap.scopeBoundsAt 0 padBuf.sym = some rootPadBox →
          ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rootPadBox)
  /-- Loop bounds cover every cropped dimension in `loopCrops r` (with converse evaluation). -/
  loopBounds_covers_crops : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∀ sa, ap.findScope? r = some sa →
      ∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
        ∀ parBox piv, ap.scopeBoundsAt (spec.loops.parentOf r) buf = some parBox →
          parBox[dim]? = some piv →
          ∀ fnEnv env lbLo lbHi,
            evalPureInterval fnEnv env sa.loopBounds = .ok (some lbLo, some lbHi) →
            ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
              OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)
  /-- Exact parent-child relationship of `scopeBoundsAt` for every loop `r` and buffer `b`:
      (1) Tiled at `(b.sym, dim) ∈ loopCrops r`: exact `parBox.set dim (intersect parBox[dim] tile)`.
      (2) Untiled internal produced inside `r`: `BoxEvalSub` of `parBox`, AND covers every
          consumer inside `r` intersected with `parBox`.
      (3) Otherwise: syntactically identical to `parBox`. -/
  scopeBounds_rel_parent : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∀ sa, ap.findScope? r = some sa →
      ∀ b ∈ spec.buffers, ∀ parBox curBox,
        ap.scopeBoundsAt (spec.loops.parentOf r) b.sym = some parBox →
        ap.scopeBoundsAt r b.sym = some curBox →
        (b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox) ∧
        (∀ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r →
          ∃ piv, parBox[dim]? = some piv ∧
            let tile : IntervalExpr :=
              ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
            curBox = parBox.set dim (IntervalExpr.intersect piv tile)) ∧
        ((∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          (b.sym ∈ spec.outputs ∨
            ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (ap.resolved.computeAt f.id)) →
          curBox = parBox) ∧
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
          (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
            ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
              ∀ outBoxes, sg.orig.outputs.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some outBoxes →
                (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                  let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                  rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                  ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                    ∃ eRaw ePar, evalPureBox fnEnv env rawIn = .ok eRaw ∧
                      evalPureBox fnEnv env parBox = .ok ePar ∧
                      ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox ePar c →
                        MathBuf.CoordInOptBox eCur c) ∧
                (∀ copyOp o ob padInp,
                  sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                  sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                  ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                    ∃ ePad ePar, evalPureBox fnEnv env (ob.take b.dims.length) = .ok ePad ∧
                      evalPureBox fnEnv env parBox = .ok ePar ∧
                      ∀ c : Coord, MathBuf.CoordInOptBox ePad c → MathBuf.CoordInOptBox ePar c →
                        MathBuf.CoordInOptBox eCur c)) ∧
        (b.sym ∉ spec.outputs → (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
          curBox = parBox ∨ curBox = List.replicate b.dims.length emptyIntervalExpr)
  /-- Every buffer in `spec.buffers` has a matching `BufferNode` in `ap.nodes`. -/
  nodes_complete : ∀ b ∈ spec.buffers,
    ∃ n, ap.findNode? b.sym = some n ∧
      n.sym = b.sym ∧ n.expr = b ∧
      n.isInput = (b.sym ∈ spec.inputs) ∧
      n.isOutput = (b.sym ∈ spec.outputs) ∧
      n.isConstant = b.constant.isSome ∧
      n.storeAt = ap.resolved.storeAt b.sym ∧
      ap.scopeBoundsAt n.storeAt b.sym = some n.allocBounds ∧
      (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs →
        ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) n.elemSize) ∧
      (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
        ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
          ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
          evalPureInt fnEnv curEnv n.elemSize = evalPureInt fnEnv rootEnv b.elemSize) ∧
      (n.needsUncropped = true ↔
        b.sym ∉ spec.inputs ∧ b.sym ∉ spec.outputs ∧ b.constant.isNone = true ∧
        ∃ f, spec.findProducer? b.sym = some f ∧ ap.resolved.computeAt f.id ≠ n.storeAt) ∧
      (n.uncroppedSym.isSome = n.needsUncropped)
  /-- Constants list matches `spec.buffers.filter (·.constant.isSome)`. -/
  constants_eq : ap.constants = spec.buffers.filter (fun b => b.constant.isSome)

/-! ### Section 1: Sanitization & Hoisting Stage Lemmas -/

theorem mem_buffers_sym_lt_nextVarId {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    b.sym.id < sched.baseVarId ∧ b.sym.id < sched.nextVarId := by
  have h1 := mem_buffers_le_specMaxVarId hb
  unfold bufferExprMaxVarId at h1
  have hle : b.sym.id ≤ specMaxVarId spec := Nat.le_trans (Nat.le_max_left _ _) h1
  rw [hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega

theorem repl_var_not_bufSym {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed) (hInit : san.initVarId = sched.nextVarId)
    {v : Var} {rhs : Expr} (hmem : (v, rhs) ∈ san.replacements) :
    v ∉ spec.buffers.map (·.sym) := by
  intro hbuf
  obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp hbuf
  have hlt := (mem_buffers_sym_lt_nextVarId hv hbMem).2
  have hge := (hwf.repl_bounds (v, rhs) hmem).1
  dsimp only at hge
  rw [hInit] at hge; rw [hbSym] at hlt; omega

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
  | [], san, san', boxes, hwf, _, _, _, _, h => by
    simp only [sanitizeExtOutputBoxes, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, by simp⟩
  | v :: rest, san, san', boxes, hwf, hInit, hExt, hOuts, hNd, h => by
    have hvOut : v ∈ spec.outputs := hOuts v List.mem_cons_self
    obtain ⟨hNotMem, hNdRest⟩ := List.nodup_cons.mp hNd
    simp only [sanitizeExtOutputBoxes, bind, Except.bind] at h
    cases hfb : spec.findBuffer? v with
    | none => simp [hfb] at h
    | some bExpr =>
      simp only [hfb] at h
      set rawBox : BoxExpr := (List.range bExpr.dims.length).map fun d =>
        IntervalExpr.bounds (.bufMin v d) (.bufMax v d)
      cases hSB : sanitizeBox san [] rawBox with
      | error _ => simp [hSB] at h
      | ok p₁ =>
        rcases p₁ with ⟨sanBox, san₁⟩; simp only [hSB] at h
        cases hRec : sanitizeExtOutputBoxes spec san₁ rest with
        | error _ => simp [hRec] at h
        | ok p₂ =>
          rcases p₂ with ⟨restBoxes, san₂⟩
          simp only [hRec, Except.ok.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          -- Prove properties of `sanitizeBox san [] rawBox`.
          have hRawVars : ∀ iv ∈ rawBox,
              (∀ e, iv.min = some e → ∀ w, exprMentionsVar w e = true → w.id < san.initVarId) ∧
              (∀ e, iv.max = some e → ∀ w, exprMentionsVar w e = true → w.id < san.initVarId) := by
            intro iv hiv
            simp only [rawBox, List.mem_map, List.mem_range] at hiv
            rcases hiv with ⟨d, _, rfl⟩
            have hvLt : v.id < san.initVarId := by
              have hle := mem_outputs_le_specMaxVarId hvOut
              rw [hInit, hv.nextVarId_eq]; unfold LoopNest.size; omega
            constructor
            · intro e he w hwm
              simp only [IntervalExpr.bounds, Option.some.injEq] at he; subst he
              simp only [Expr.bufMin, exprMentionsVar, beq_iff_eq] at hwm; subst hwm; exact hvLt
            · intro e he w hwm
              simp only [IntervalExpr.bounds, Option.some.injEq] at he; subst he
              simp only [Expr.bufMax, exprMentionsVar, beq_iff_eq] at hwm; subst hwm; exact hvLt
          obtain ⟨hwf₁, hext₁, hlenSB, hSBProps⟩ := sanitizeBox_props hwf hRawVars hSB
          -- Show `sanBox` is bounded & mentions only replacement vars!
          have hSanBoxExtra : ∀ {sA sB : Sanitizer} {ds : List Nat} {sb : BoxExpr},
              sA.WellFormed → sA.externalSyms = spec.inputs ++ spec.outputs →
              sanitizeBox sA [] (ds.map fun d => IntervalExpr.bounds (.bufMin v d) (.bufMax v d)) = .ok (sb, sB) →
              isBoundedBox sb = true ∧
              ∀ iv ∈ sb,
                (∀ e, iv.min = some e → exprHasNoBufField e = true ∧
                  ∀ w, exprMentionsVar w e = true → ∃ rhs, (w, rhs) ∈ sB.replacements) ∧
                (∀ e, iv.max = some e → exprHasNoBufField e = true ∧
                  ∀ w, exprMentionsVar w e = true → ∃ rhs, (w, rhs) ∈ sB.replacements) := by
            intro sA sB ds
            induction ds generalizing sA with
            | nil =>
              intro sb _ _ h0; simp only [List.map_nil, sanitizeBox, Except.ok.injEq, Prod.mk.injEq] at h0
              rcases h0 with ⟨rfl, rfl⟩; exact ⟨rfl, by simp⟩
            | cons d restD ih =>
              intro sb hwfA hExtA h0
              have hvInExt : v ∈ sA.externalSyms := by rw [hExtA]; exact List.mem_append_right _ hvOut
              simp only [List.map_cons, sanitizeBox, bind, Except.bind] at h0
              cases hIv : sanitizeInterval sA [] (IntervalExpr.bounds (.bufMin v d) (.bufMax v d)) with
              | error _ => simp [hIv] at h0
              | ok pIv =>
                rcases pIv with ⟨iv', sanHi⟩; simp only [hIv] at h0
                cases hRest : sanitizeBox sanHi [] (restD.map fun d => IntervalExpr.bounds (.bufMin v d) (.bufMax v d)) with
                | error _ => simp [hRest] at h0
                | ok pr =>
                  rcases pr with ⟨sbRest, sEnd⟩
                  simp only [hRest, Except.ok.injEq, Prod.mk.injEq] at h0
                  rcases h0 with ⟨rfl, rfl⟩
                  -- Unpack `hIv`
                  simp only [sanitizeInterval, sanitizeOptExpr, IntervalExpr.bounds,
                    Expr.bufMin, Expr.bufMax, sanitizeExpr, hvInExt, ↓reduceIte, bind, Except.bind] at hIv
                  rcases hLo : sA.addReplacement (.bufField v (.min d)) with ⟨gvLo, sanLo⟩
                  have hExtLo : sA.Extends sanLo := by
                    have he := Sanitizer.addReplacement_extends sA (.bufField v (.min d)); rw [hLo] at he; exact he
                  have hvInExtLo : v ∈ sanLo.externalSyms := by rw [hExtLo.ext_eq]; exact hvInExt
                  simp only [hLo, hvInExtLo, ↓reduceIte] at hIv
                  rcases hHi : sanLo.addReplacement (.bufField v (.max d)) with ⟨gvHi, sanHi'⟩
                  simp only [hHi, Except.ok.injEq, Prod.mk.injEq] at hIv
                  rcases hIv with ⟨rfl, rfl⟩
                  have hExtHi : sanLo.Extends sanHi' := by
                    have he := Sanitizer.addReplacement_extends sanLo (.bufField v (.max d)); rw [hHi] at he; exact he
                  have hwfLo : sanLo.WellFormed := by
                    have hw := Sanitizer.addReplacement_wellFormed hwfA (rhs := .bufField v (.min d)) rfl
                      (fun u hu => by simp only [exprMentionsVar, beq_iff_eq] at hu; subst hu; exact Nat.lt_of_lt_of_le (hwfA.ext_lt u hvInExt) hwfA.init_le)
                    rw [hLo] at hw; exact hw
                  have hwfHi : sanHi'.WellFormed := by
                    have hw := Sanitizer.addReplacement_wellFormed hwfLo (rhs := .bufField v (.max d)) rfl
                      (fun u hu => by simp only [exprMentionsVar, beq_iff_eq] at hu; subst hu; exact Nat.lt_of_lt_of_le (hwfLo.ext_lt u hvInExtLo) hwfLo.init_le)
                    rw [hHi] at hw; exact hw
                  have hRawRestVars : ∀ iv ∈ restD.map (fun d => IntervalExpr.bounds (.bufMin v d) (.bufMax v d)),
                      (∀ e, iv.min = some e → ∀ w, exprMentionsVar w e = true → w.id < sanHi'.initVarId) ∧
                      (∀ e, iv.max = some e → ∀ w, exprMentionsVar w e = true → w.id < sanHi'.initVarId) := by
                    intro iv hiv; simp only [List.mem_map] at hiv; rcases hiv with ⟨d', _, rfl⟩
                    have hvLt : v.id < sanHi'.initVarId := hwfHi.ext_lt v ((hExtLo.trans hExtHi).ext_eq ▸ hvInExt)
                    constructor
                    · intro e he w hwm
                      simp only [IntervalExpr.bounds, Option.some.injEq] at he; subst he
                      simp only [Expr.bufMin, exprMentionsVar, beq_iff_eq] at hwm; subst hwm; exact hvLt
                    · intro e he w hwm
                      simp only [IntervalExpr.bounds, Option.some.injEq] at he; subst he
                      simp only [Expr.bufMax, exprMentionsVar, beq_iff_eq] at hwm; subst hwm; exact hvLt
                  obtain ⟨_, hExtEnd, _, _⟩ := sanitizeBox_props hwfHi hRawRestVars hRest
                  obtain ⟨hBndR, hExtraR⟩ := ih hwfHi ((hExtLo.trans hExtHi).ext_eq.trans hExtA) hRest
                  refine ⟨by simp [isBoundedBox, isBoundedInterval] at hBndR ⊢; exact hBndR, ?_⟩
                  intro iv hiv
                  rcases List.mem_cons.mp hiv with rfl | hmemR
                  · constructor
                    · intro e he; simp at he; subst he
                      refine ⟨rfl, fun w hwm => ?_⟩
                      simp only [exprMentionsVar, beq_iff_eq] at hwm; subst hwm
                      refine ⟨.bufField v (.min d), hExtEnd.repl_sub _ (hExtHi.repl_sub _ ?_)⟩
                      unfold Sanitizer.addReplacement at hLo
                      simp only [Prod.mk.injEq] at hLo
                      rw [← hLo.1, ← hLo.2]; simp
                    · intro e he; simp at he; subst he
                      refine ⟨rfl, fun w hwm => ?_⟩
                      simp only [exprMentionsVar, beq_iff_eq] at hwm; subst hwm
                      refine ⟨.bufField v (.max d), hExtEnd.repl_sub _ ?_⟩
                      unfold Sanitizer.addReplacement at hHi
                      simp only [Prod.mk.injEq] at hHi
                      rw [← hHi.1, ← hHi.2]; simp
                  · exact hExtraR iv hmemR
          obtain ⟨hBndSB, hReplSB⟩ := hSanBoxExtra hwf hExt hSB
          obtain ⟨hwf₂, hext₂, hMapEq, hRestProps⟩ :=
            sanitizeExtOutputBoxes_props hv hwf₁ (hext₁.init_eq.trans hInit) (hext₁.ext_eq.trans hExt)
              (fun w hw => hOuts w (List.mem_cons_of_mem _ hw)) hNdRest hRec
          refine ⟨hwf₂, hext₁.trans hext₂, by simp [hMapEq], ?_⟩
          intro w box hmem
          rcases List.mem_cons.mp hmem with heq | hmemR
          · simp only [Prod.mk.injEq] at heq; rcases heq with ⟨rfl, rfl⟩
            refine ⟨bExpr, hfb, by simpa [rawBox] using hlenSB, hBndSB, ?_, ?_⟩
            · intro sanFull hExtFull hwfFull iv hiv
              obtain ⟨h1, h2⟩ := hSBProps iv hiv
              obtain ⟨r1, r2⟩ := hReplSB iv hiv
              have hExt1Full : san₁.Extends sanFull := hext₂.trans hExtFull
              have hInitFull : sanFull.initVarId = sched.nextVarId :=
                hExt1Full.init_eq.trans (hext₁.init_eq.trans hInit)
              constructor
              · intro e he
                obtain ⟨hp, hvs⟩ := h1 e he
                obtain ⟨hnb, hrepl⟩ := r1 e he
                refine ⟨hp, hnb, fun u hum => ?_⟩
                obtain ⟨rhs, hr⟩ := hrepl u hum
                have hrFull := hExt1Full.repl_sub _ hr
                exact okVarAtScope_of_sanitized hwfFull hInitFull
                  (Nat.lt_of_lt_of_le (hvs u hum).1 hExt1Full.next_le)
                  (repl_var_not_bufSym hv hwfFull hInitFull hrFull)
                  (Or.inr ⟨rhs, hrFull⟩)
              · intro e he
                obtain ⟨hp, hvs⟩ := h2 e he
                obtain ⟨hnb, hrepl⟩ := r2 e he
                refine ⟨hp, hnb, fun u hum => ?_⟩
                obtain ⟨rhs, hr⟩ := hrepl u hum
                have hrFull := hExt1Full.repl_sub _ hr
                exact okVarAtScope_of_sanitized hwfFull hInitFull
                  (Nat.lt_of_lt_of_le (hvs u hum).1 hExt1Full.next_le)
                  (repl_var_not_bufSym hv hwfFull hInitFull hrFull)
                  (Or.inr ⟨rhs, hrFull⟩)
            · intro fnEnv sanFull rootEnv sanEnv curEnv ob hExtFull hSound hLk
              rw [sanitizeBox_evalPureBox_eq hwf (hext₂.trans hExtFull) hSound hRawVars hSB]
              suffices ∀ (ds : List Nat),
                  evalPureBox fnEnv rootEnv (ds.map fun d => IntervalExpr.bounds (.bufMin w d) (.bufMax w d)) =
                    .ok (ds.map fun d => (some (ob.dim d).min, some (ob.dim d).max)) from
                this (List.range bExpr.dims.length)
              intro ds
              induction ds with
              | nil => rfl
              | cons d restD ihD =>
                simp only [List.map_cons, evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at ihD ⊢
                have hEvIv : evalPureInterval fnEnv rootEnv (IntervalExpr.bounds (.bufMin w d) (.bufMax w d)) =
                    .ok (some (ob.dim d).min, some (ob.dim d).max) := by
                  rw [evalPureInterval_iff]
                  exact ⟨by unfold OptEndpointEval evalPureInt evalPureExpr; simp [IntervalExpr.bounds, Expr.bufMin, evalExpr, hLk, evalBufField, Except.map, bind, Except.bind],
                         by unfold OptEndpointEval evalPureInt evalPureExpr; simp [IntervalExpr.bounds, Expr.bufMax, evalExpr, hLk, evalBufField, Except.map, bind, Except.bind]⟩
                rw [hEvIv, ihD]
          · exact hRestProps w box hmemR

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
  | [], san, san', sInps, hwf, _, _, h => by
    simp only [sanitizeFuncInputs, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, fun _ _ _ h1 => by simp at h1⟩
  | inp :: rest, san, san', sInps, hwf, hInit, hInps, h => by
    simp only [sanitizeFuncInputs, bind, Except.bind] at h
    cases h1 : sanitizeFuncInput san outDims inp with | error _ => simp [h1] at h | ok p₁ =>
    rcases p₁ with ⟨s, san₁⟩; simp only [h1] at h
    cases h2 : sanitizeFuncInputs san₁ outDims rest with | error _ => simp [h2] at h | ok p₂ =>
    rcases p₂ with ⟨rs, san₂⟩
    simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
    obtain ⟨hwf₁, hext₁, hOrig, hLenB, hLenIC, hLenOC, hLenOS, hB, hIC, hOC, hOS, hShape, hEvB, hEvC, hEvIB⟩ :=
      sanitizeFuncInput_props hv hwf hInit hf (hInps inp List.mem_cons_self) h1
    obtain ⟨hwf₂, hext₂, hLenR, hRest⟩ :=
      sanitizeFuncInputs_props hv hf hwf₁ (hext₁.init_eq.trans hInit)
        (fun x hx => hInps x (List.mem_cons_of_mem _ hx)) h2
    refine ⟨hwf₂, hext₁.trans hext₂, by simp [hLenR], ?_⟩
    intro i sinp origInp hgi hgo
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hgi hgo
      subst hgi; subst hgo
      refine ⟨hOrig, hLenB, hLenIC, hLenOC, hLenOS, hShape, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro iv hiv; obtain ⟨a, b⟩ := hB iv hiv
        exact ⟨fun e he => by
            obtain ⟨hp, hnb, hvs⟩ := a e he
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
          fun e he => by
            obtain ⟨hp, hnb, hvs⟩ := b e he
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
      · intro iv hiv; obtain ⟨a, b⟩ := hIC iv hiv
        exact ⟨fun e he => by
            obtain ⟨hp, hnb, hvs⟩ := a e he
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
          fun e he => by
            obtain ⟨hp, hnb, hvs⟩ := b e he
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
      · intro iv hiv; obtain ⟨a, b⟩ := hOC iv hiv
        exact ⟨fun e he => by
            obtain ⟨hp, hnb, hvs⟩ := a e he
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
          fun e he => by
            obtain ⟨hp, hnb, hvs⟩ := b e he
            exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
      · obtain ⟨hp, hnb, hvs⟩ := hOS
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩
      · intro fnEnv sanFull rootEnv sanEnv curEnv hExtFull hSound
        exact hEvB (hext₂.trans hExtFull) hSound
      · intro fnEnv sanFull rootEnv sanEnv curEnv hExtFull hSound
        exact hEvC (hext₂.trans hExtFull) hSound
      · intro fnEnv sanFull rootEnv sanEnv curEnv dimBounds hExtFull hSound hDimLoc
        exact hEvIB (hext₂.trans hExtFull) hSound hDimLoc
    | succ i' =>
      simp only [List.getElem?_cons_succ] at hgi hgo
      obtain ⟨r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13⟩ := hRest i' sinp origInp hgi hgo
      refine ⟨r1, r2, r3, r4, r5, r6, ?_, ?_, ?_, ?_, r11, r12, ?_⟩
      · intro iv hiv; obtain ⟨a, b⟩ := r7 iv hiv
        exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩,
          fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩⟩
      · intro iv hiv; obtain ⟨a, b⟩ := r8 iv hiv
        exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩,
          fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩⟩
      · intro iv hiv; obtain ⟨a, b⟩ := r9 iv hiv
        exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩,
          fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩⟩
      · obtain ⟨hp, hnb, hvs⟩ := r10
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩
      · intro fnEnv sanFull rootEnv sanEnv curEnv dimBounds hExtFull hSound hDimLoc
        exact r13 hExtFull hSound (fun v hv' => by
          rw [hext₁.init_eq, hext₁.ext_eq]; exact hDimLoc v hv')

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
  | [], san, san', res, hwf, _, _, h => by
    simp only [sanitizeLoopNodes, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, fun _ _ _ h1 => by simp at h1⟩
  | node :: rest, san, san', res, hwf, hInit, hNodes, h => by
    simp only [sanitizeLoopNodes, bind, Except.bind] at h
    cases h1 : sanitizeExpr san [] node.step with | error _ => simp [h1] at h | ok p₁ =>
    rcases p₁ with ⟨step', san₁⟩; simp only [h1] at h
    cases h2 : sanitizeExpr san₁ [] node.maxWorkers with | error _ => simp [h2] at h | ok p₂ =>
    rcases p₂ with ⟨mw', san₂⟩; simp only [h2] at h
    cases h3 : sanitizeLoopNodes san₂ rest with | error _ => simp [h3] at h | ok p₃ =>
    rcases p₃ with ⟨rest', san₃⟩
    simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
    have hnLe : loopNodeMaxVarId node ≤ specMaxVarId spec := mem_loops_le_specMaxVarId (hNodes node List.mem_cons_self)
    have hBaseLe : sched.baseVarId ≤ san.initVarId := by
      rw [hInit, hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
    have hStepV : ∀ v, exprMentionsVar v node.step = true → v.id < sched.baseVarId := by
      intro v hvm; have := Nat.le_trans (loopNode_step_mentions_le hvm) hnLe; rw [hv.baseVarId_eq]; omega
    have hMwV : ∀ v, exprMentionsVar v node.maxWorkers = true → v.id < sched.baseVarId := by
      intro v hvm; have := Nat.le_trans (loopNode_maxWorkers_mentions_le hvm) hnLe; rw [hv.baseVarId_eq]; omega
    obtain ⟨hwf₁, hext₁, _, hpS, hvsS⟩ :=
      sanitizeExpr_props node.step hwf (fun v hvm => Nat.lt_of_lt_of_le (hStepV v hvm) hBaseLe) h1
    obtain ⟨hwf₂, hext₂, _, hpM, hvsM⟩ :=
      sanitizeExpr_props node.maxWorkers hwf₁ (fun v hvm => hext₁.init_eq ▸ Nat.lt_of_lt_of_le (hMwV v hvm) hBaseLe) h2
    obtain ⟨hwf₃, hext₃, hLenR, hRest⟩ :=
      sanitizeLoopNodes_props hv hwf₂ ((hext₁.trans hext₂).init_eq.trans hInit)
        (fun x hx => hNodes x (List.mem_cons_of_mem _ hx)) h3
    refine ⟨hwf₃, hext₁.trans (hext₂.trans hext₃), by simp [hLenR], ?_⟩
    intro i p nd hgp hgn
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hgp hgn; subst hgp; subst hgn
      have hExt13 : san₁.Extends san₃ := hext₂.trans hext₃
      refine ⟨⟨hpS, sanitizeExpr_noBufField _ h1, fun v hvm => ?_⟩,
              ⟨hpM, sanitizeExpr_noBufField _ h2, fun v hvm => ?_⟩, ?_⟩
      · obtain ⟨hLt, hNe, hSrc⟩ := hvsS v hvm
        refine ⟨Nat.lt_of_lt_of_le hLt hExt13.next_le, hNe, ?_⟩
        rcases hSrc with ⟨_, hmO⟩ | ⟨r, hr⟩
        · exact Or.inl (hStepV v hmO)
        · exact Or.inr ⟨r, hExt13.repl_sub _ hr⟩
      · obtain ⟨hLt, hNe, hSrc⟩ := hvsM v hvm
        refine ⟨Nat.lt_of_lt_of_le hLt hext₃.next_le, hext₁.ext_eq ▸ hNe, ?_⟩
        rcases hSrc with ⟨_, hmO⟩ | ⟨r, hr⟩
        · exact Or.inl (hMwV v hmO)
        · exact Or.inr ⟨r, hext₃.repl_sub _ hr⟩
      · intro fnEnv sanFull rootEnv sanEnv curEnv hExtFull hSound
        exact ⟨sanitizeExpr_evalPureInt_eq hwf (hExt13.trans hExtFull) hSound
                 (fun v hvm => Nat.lt_of_lt_of_le (hStepV v hvm) hBaseLe) h1,
               sanitizeExpr_evalPureInt_eq hwf₁ (hext₃.trans hExtFull) hSound
                 (fun v hvm => hext₁.init_eq ▸ Nat.lt_of_lt_of_le (hMwV v hvm) hBaseLe) h2⟩
    | succ i' =>
      simp only [List.getElem?_cons_succ] at hgp hgn
      obtain ⟨r1, r2, r3⟩ := hRest i' p nd hgp hgn
      refine ⟨⟨r1.1, r1.2.1, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := r1.2.2 v hvm; exact ⟨hLt, (hext₁.trans hext₂).ext_eq ▸ hNe, hSrc⟩⟩,
        ⟨r2.1, r2.2.1, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := r2.2.2 v hvm; exact ⟨hLt, (hext₁.trans hext₂).ext_eq ▸ hNe, hSrc⟩⟩, r3⟩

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
  | [], san, san', res, hwf, _, _, _, h => by
    simp only [sanitizeInternalElemSizes, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, List.nodup_nil, by simp, by simp⟩
  | b :: rest, san, san', res, hwf, hInit, hBufs, hNd, h => by
    simp only [List.map_cons, List.nodup_cons] at hNd
    obtain ⟨hNotInRest, hNdRest⟩ := hNd
    simp only [sanitizeInternalElemSizes, bind, Except.bind] at h
    by_cases hExtB : (b.sym ∈ spec.inputs || b.sym ∈ spec.outputs) = true
    · simp only [hExtB, ↓reduceIte] at h
      cases hr : sanitizeInternalElemSizes spec san rest with | error _ => simp [hr] at h | ok pr =>
      rcases pr with ⟨rest', san₁⟩
      simp only [hr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, hNdR, hMemR, hRestP⟩ :=
        sanitizeInternalElemSizes_props hv hwf hInit (fun x hx => hBufs x (List.mem_cons_of_mem _ hx)) hNdRest hr
      refine ⟨hwf₁, hext₁, hNdR, fun p hp => by
          obtain ⟨x, hx, hxp⟩ := hMemR p hp; exact ⟨x, List.mem_cons_of_mem _ hx, hxp⟩, ?_⟩
      intro x hx hni hno
      rcases List.mem_cons.mp hx with rfl | hxr
      · simp [hni, hno] at hExtB
      · exact hRestP x hxr hni hno
    · simp only [hExtB, Bool.false_eq_true, ↓reduceIte] at h
      have hniB : b.sym ∉ spec.inputs := by intro hc; simp [hc] at hExtB
      have hnoB : b.sym ∉ spec.outputs := by intro hc; simp [hc] at hExtB
      cases hcb : b.constant with
      | some cb =>
        simp only [hcb] at h
        by_cases hlen : (b.dims.length != cb.dims.length) = true
        · simp [hlen] at h
        · simp only [hlen, Bool.false_eq_true, ↓reduceIte] at h
          have hLenEq : b.dims.length = cb.dims.length := by
            simp only [bne_iff_ne, ne_eq] at hlen; omega
          cases hr : sanitizeInternalElemSizes spec san rest with | error _ => simp [hr] at h | ok pr =>
          rcases pr with ⟨rest', san₁⟩
          simp only [hr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
          obtain ⟨hwf₁, hext₁, hNdR, hMemR, hRestP⟩ :=
            sanitizeInternalElemSizes_props hv hwf hInit (fun x hx => hBufs x (List.mem_cons_of_mem _ hx)) hNdRest hr
          refine ⟨hwf₁, hext₁, hNdR, fun p hp => by
              obtain ⟨x, hx, hxp⟩ := hMemR p hp; exact ⟨x, List.mem_cons_of_mem _ hx, hxp⟩, ?_⟩
          intro x hx hni hno
          rcases List.mem_cons.mp hx with rfl | hxr
          · exact ⟨fun cb' hcb' => by rw [hcb] at hcb'; simp at hcb'; subst hcb'; exact hLenEq,
                   fun hn => by simp [hcb] at hn⟩
          · exact hRestP x hxr hni hno
      | none =>
        simp only [hcb] at h
        split at h
        · simp at h
        · cases hsz : sanitizeExpr san [] b.elemSize with | error _ => simp [hsz] at h | ok p₁ =>
          rcases p₁ with ⟨sz', san₁⟩; simp only [hsz] at h
          cases hr : sanitizeInternalElemSizes spec san₁ rest with | error _ => simp [hr] at h | ok p₂ =>
          rcases p₂ with ⟨rest', san₂⟩
          simp only [hr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
          have hbLe : bufferExprMaxVarId b ≤ specMaxVarId spec := mem_buffers_le_specMaxVarId (hBufs b List.mem_cons_self)
          have hBaseLe : sched.baseVarId ≤ san.initVarId := by
            rw [hInit, hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
          have hSzV : ∀ v, exprMentionsVar v b.elemSize = true → v.id < sched.baseVarId := by
            intro v hvm; have := Nat.le_trans (bufferExpr_elemSize_mentions_le hvm) hbLe; rw [hv.baseVarId_eq]; omega
          obtain ⟨hwf₁, hext₁, _, hpSz, hvsSz⟩ :=
            sanitizeExpr_props b.elemSize hwf (fun v hvm => Nat.lt_of_lt_of_le (hSzV v hvm) hBaseLe) hsz
          obtain ⟨hwf₂, hext₂, hNdR, hMemR, hRestP⟩ :=
            sanitizeInternalElemSizes_props hv hwf₁ (hext₁.init_eq.trans hInit)
              (fun x hx => hBufs x (List.mem_cons_of_mem _ hx)) hNdRest hr
          have hNotMemRest : b.sym ∉ rest'.map Prod.fst := by
            intro hm; obtain ⟨p, hp, hpf⟩ := List.mem_map.mp hm
            obtain ⟨x, hx, hxs, _⟩ := hMemR p hp
            exact hNotInRest (List.mem_map.mpr ⟨x, hx, hxs.trans hpf⟩)
          refine ⟨hwf₂, hext₁.trans hext₂, List.nodup_cons.mpr ⟨hNotMemRest, hNdR⟩, ?_, ?_⟩
          · intro p hp
            rcases List.mem_cons.mp hp with rfl | hpr
            · exact ⟨b, List.mem_cons_self, rfl, hniB, hnoB, by simp [hcb]⟩
            · obtain ⟨x, hx, hxp⟩ := hMemR p hpr; exact ⟨x, List.mem_cons_of_mem _ hx, hxp⟩
          · intro x hx hni hno
            rcases List.mem_cons.mp hx with rfl | hxr
            · refine ⟨fun cb' hcb' => by simp [hcb] at hcb', fun _ => ?_⟩
              refine ⟨sz', by simp, hpSz, sanitizeExpr_noBufField _ hsz, fun v hvm => ?_, ?_⟩
              · obtain ⟨hLt, hNe, hSrc⟩ := hvsSz v hvm
                refine ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe, ?_⟩
                rcases hSrc with ⟨_, hmO⟩ | ⟨r, hr⟩
                · exact Or.inl (hSzV v hmO)
                · exact Or.inr ⟨r, hext₂.repl_sub _ hr⟩
              · intro fnEnv sanFull rootEnv sanEnv curEnv hExtFull hSound
                exact sanitizeExpr_evalPureInt_eq hwf (hext₂.trans hExtFull) hSound
                  (fun v hvm => Nat.lt_of_lt_of_le (hSzV v hvm) hBaseLe) hsz
            · obtain ⟨hc1, hc2⟩ := hRestP x hxr hni hno
              refine ⟨hc1, fun hNone => ?_⟩
              obtain ⟨sz, hFind, hp, hnb, hvs, hEv⟩ := hc2 hNone
              have hne : (b.sym == x.sym) = false := beq_false_of_ne fun heq =>
                hNotInRest (List.mem_map.mpr ⟨x, hxr, heq.symm⟩)
              refine ⟨sz, by simp [hne, hFind], hp, hnb, fun v hvm => ?_, hEv⟩
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩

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
    unfold allocateHoistedScalars
    cases hk : sf.orig.kind with
    | copy _ _ =>
      have ih := allocateHoistedScalars_props nextId rest
      dsimp only at ih ⊢
      rcases hRec : allocateHoistedScalars nextId rest with ⟨rest', allRest, nextId₂⟩
      rw [hRec] at ih
      obtain ⟨hLe, hLen, hNd, hRange, hGet⟩ := ih
      refine ⟨hLe, by simp [hLen], hNd, fun p hp => ?_, ?_⟩
      · obtain ⟨h1, h2, sf0, hsf0, hck0, hsc⟩ := hRange p hp
        exact ⟨h1, h2, sf0, List.mem_cons_of_mem _ hsf0, hck0, hsc⟩
      · intro i sf' sf0 h1 h2
        cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at h1 h2; subst h1; subst h2
          exact ⟨rfl, rfl, rfl, rfl, fun _ _ _ hcall => by rw [hk] at hcall; simp at hcall⟩
        | succ i' =>
          simp only [List.getElem?_cons_succ] at h1 h2
          exact hGet i' sf' sf0 h1 h2
    | call _ _ _ =>
      let svs : List (Var × Expr) := (sf.scalars.zipIdx).map fun (e, k) => (⟨nextId + k⟩, e)
      let nextId₁ := nextId + sf.scalars.length
      have ih := allocateHoistedScalars_props nextId₁ rest
      dsimp only at ih ⊢
      rcases hRec : allocateHoistedScalars nextId₁ rest with ⟨rest', allRest, nextId₂⟩
      rw [hRec] at ih
      obtain ⟨hLe, hLen, hNdR, hRangeR, hGetR⟩ := ih
      have hSvsNodup : (svs.map Prod.fst).Nodup := by
        unfold List.Nodup
        rw [List.pairwise_iff_getElem]
        intro a b ha hb hlt hab
        simp only [svs, List.map_map, List.getElem_map, Function.comp_apply, List.getElem_zipIdx,
          Var.mk.injEq] at hab
        omega
      have hSvsRange : ∀ p ∈ svs, nextId ≤ p.1.id ∧ p.1.id < nextId₁ ∧ p.2 ∈ sf.scalars := by
        intro p hp
        simp only [svs, List.mem_map] at hp
        rcases hp with ⟨⟨e, k⟩, hmem, rfl⟩
        obtain ⟨j, hj, hget⟩ := List.getElem_of_mem hmem
        have hj' : j < sf.scalars.length := by simpa using hj
        simp only [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hget
        rcases hget with ⟨he, hk'⟩
        dsimp only [nextId₁] at hk' ⊢
        refine ⟨by omega, by omega, by rw [← he]; exact List.getElem_mem hj'⟩
      have hDisj : ∀ x ∈ svs.map Prod.fst, x ∉ allRest.map Prod.fst := by
        intro x hx1 hx2
        obtain ⟨p1, hp1, rfl⟩ := List.mem_map.mp hx1
        obtain ⟨p2, hp2, hEq⟩ := List.mem_map.mp hx2
        have h1 := (hSvsRange p1 hp1).2.1
        have h2 := (hRangeR p2 hp2).1
        rw [hEq] at h2; omega
      refine ⟨Nat.le_trans (Nat.le_add_right nextId _) hLe, by simp [hLen],
        by rw [List.map_append]; exact List.nodup_append.mpr ⟨hSvsNodup, hNdR, fun x hx y hy hxy => hDisj x hx (hxy ▸ hy)⟩, ?_, ?_⟩
      · intro p hp
        rcases List.mem_append.mp hp with hp1 | hp2
        · obtain ⟨a, b, c⟩ := hSvsRange p hp1
          exact ⟨a, Nat.lt_of_lt_of_le b hLe, sf, List.mem_cons_self, ⟨_, _, _, hk⟩, c⟩
        · obtain ⟨a, b, sf0, hsf0, hck0, c⟩ := hRangeR p hp2
          exact ⟨Nat.le_trans (Nat.le_add_right _ _) a, b, sf0, List.mem_cons_of_mem _ hsf0, hck0, c⟩
      · intro i sf' sf0 h1 h2
        cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at h1 h2; subst h1; subst h2
          refine ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => ⟨by simp, fun p hp => List.mem_append_left _ hp, ?_⟩⟩
          intro k p es hgp hge
          simp only [List.getElem?_map, List.getElem?_zipIdx, hge, Option.map_some,
            Option.some.injEq] at hgp
          rw [← hgp]
        | succ i' =>
          simp only [List.getElem?_cons_succ] at h1 h2
          obtain ⟨c1, c2, c3, c4, c5⟩ := hGetR i' sf' sf0 h1 h2
          exact ⟨c1, c2, c3, c4, fun op os at' hck => by
            obtain ⟨l1, l2, l3⟩ := c5 op os at' hck
            exact ⟨l1, fun p hp => List.mem_append_right _ (l2 p hp), l3⟩⟩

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
  unfold sanitizeFuncRaw at h
  simp only [bind, Except.bind] at h
  set outDims := (f.outputs.head?.map (·.dims)).getD []
  cases hInps : sanitizeFuncInputs san outDims f.inputs with | error _ => simp [hInps] at h | ok p₁ =>
  rcases p₁ with ⟨sInps, san₁⟩; simp only [hInps] at h
  obtain ⟨hwf₁, hext₁, hLenInps, hInpsP⟩ :=
    sanitizeFuncInputs_props hv hf hwf hInit (fun _ hmem => hmem) hInps
  cases hk : f.kind with
  | call opId scalars attrs =>
    simp only [hk] at h
    cases hSc : sanitizeExprList san₁ [] scalars with | error _ => simp [hSc] at h | ok p₂ =>
    rcases p₂ with ⟨sScalars, san₂⟩
    simp only [hSc, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
    have hfLe : funcMaxVarId f ≤ specMaxVarId spec := mem_funcs_le_specMaxVarId hf
    have hBaseLe : sched.baseVarId ≤ san₁.initVarId := by
      rw [hext₁.init_eq, hInit, hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
    have hScVars : ∀ v, exprMentionsVarList v scalars = true → v.id < sched.baseVarId := by
      intro v hvm; have := Nat.le_trans (func_callScalars_mentions_le hk hvm) hfLe; rw [hv.baseVarId_eq]; omega
    obtain ⟨hwf₂, hext₂, _, hpSc, hvsSc⟩ :=
      sanitizeExprList_props scalars hwf₁ (fun v hvm => Nat.lt_of_lt_of_le (hScVars v hvm) hBaseLe) hSc
    -- Length and mapM eval equivalence of `sanitizeExprList`
    have hScLenAndEval : ∀ {sA sB : Sanitizer} {xs ys : List Expr},
        sA.WellFormed → (∀ v, exprMentionsVarList v xs = true → v.id < sA.initVarId) →
        sanitizeExprList sA [] xs = .ok (ys, sB) →
        ys.length = xs.length ∧
        ∀ {fnEnv : PureExprEnv} {sanFull : Sanitizer} {rootEnv sanEnv curEnv : Env},
          sB.Extends sanFull → sanFull.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
          ys.mapM (evalPureInt fnEnv curEnv) = xs.mapM (evalPureInt fnEnv rootEnv) := by
      intro sA sB xs
      induction xs generalizing sA with
      | nil =>
        intro ys _ _ h0; simp only [sanitizeExprList, Except.ok.injEq, Prod.mk.injEq] at h0
        rcases h0 with ⟨rfl, rfl⟩; exact ⟨rfl, fun _ _ => rfl⟩
      | cons x rest ih =>
        intro ys hwfA hxV h0
        simp only [sanitizeExprList, bind, Except.bind] at h0
        cases hx : sanitizeExpr sA [] x with | error _ => simp [hx] at h0 | ok px =>
        rcases px with ⟨x', sM⟩; simp only [hx] at h0
        cases hr : sanitizeExprList sM [] rest with | error _ => simp [hr] at h0 | ok pr =>
        rcases pr with ⟨rest', sE⟩
        simp only [hr, Except.ok.injEq, Prod.mk.injEq] at h0; rcases h0 with ⟨rfl, rfl⟩
        obtain ⟨hwfM, hextM, _, _, _⟩ :=
          sanitizeExpr_props x hwfA (fun v hvm => hxV v (by simp [exprMentionsVarList, hvm])) hx
        obtain ⟨_, hextE, _, _, _⟩ :=
          sanitizeExprList_props rest hwfM (fun v hvm => hextM.init_eq ▸ hxV v (by simp [exprMentionsVarList, hvm])) hr
        obtain ⟨hlenR, hEvR⟩ := ih hwfM (fun v hvm => hextM.init_eq ▸ hxV v (by simp [exprMentionsVarList, hvm])) hr
        refine ⟨by simp [hlenR], fun hExtFull hSound => ?_⟩
        have hEqHd := sanitizeExpr_evalPureInt_eq hwfA (hextE.trans hExtFull) hSound
          (fun v hvm => hxV v (by simp [exprMentionsVarList, hvm])) hx
        have hEqTl := hEvR hExtFull hSound
        simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure, hEqHd, hEqTl]
    obtain ⟨hLenSc, hEvSc⟩ :=
      hScLenAndEval hwf₁ (fun v hvm => Nat.lt_of_lt_of_le (hScVars v hvm) hBaseLe) hSc
    refine ⟨hwf₂, hext₁.trans hext₂, rfl, hLenInps, ?_, ?_, ?_, fun _ _ hcp => by simp at hcp⟩
    · intro i sinp origInp hgi hgo
      obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13⟩ := hInpsP i sinp origInp hgi hgo
      refine ⟨p1, p2, p3, p4, p5, p6, ?_, ?_, ?_, ?_,
        fun hExtFull hSound => p11 (hext₂.trans hExtFull) hSound,
        fun hExtFull hSound => p12 (hext₂.trans hExtFull) hSound,
        fun hExtFull hSound hDim => p13 (hext₂.trans hExtFull) hSound hDim⟩
      · intro iv hiv; obtain ⟨a, b⟩ := p7 iv hiv
        exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
          fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
      · intro iv hiv; obtain ⟨a, b⟩ := p8 iv hiv
        exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
          fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
      · intro iv hiv; obtain ⟨a, b⟩ := p9 iv hiv
        exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
          fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
      · obtain ⟨hp, hnb, hvs⟩ := p10
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩
    · refine ⟨hpSc, sanitizeExprList_noBufField _ hSc, fun v hvm => ?_⟩
      obtain ⟨hLt, hNe, hSrc⟩ := hvsSc v hvm
      refine ⟨hLt, hext₁.ext_eq ▸ hNe, ?_⟩
      rcases hSrc with ⟨_, hmO⟩ | ⟨r, hr⟩
      · exact Or.inl (hScVars v hmO)
      · exact Or.inr ⟨r, hr⟩
    · intro opId' sc' at' hck
      simp only [FuncKind.call.injEq] at hck; rcases hck with ⟨_, rfl, _⟩
      exact ⟨hLenSc, fun hExtFull hSound => hEvSc hExtFull hSound⟩
  | copy copyOp isPadded =>
    simp only [hk] at h
    split at h
    · simp at h
    · rename_i hNoBadPt
      have hAllPts : (sInps.all fun sinp => sinp.bounds.all fun iv =>
          match iv.min, iv.max with | some e₁, some e₂ => exprBeq e₁ e₂ && isCopyPointExpr e₁ | _, _ => false) = true := by
        simp only [Bool.not_eq_true'] at hNoBadPt
        exact Bool.eq_true_of_not_eq_false hNoBadPt
      have hPtsOk : ∀ sinp ∈ sInps, ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e ∧ isCopyPointExpr e = true := by
        intro sinp hsinp iv hiv
        have h1 := List.all_eq_true.mp (List.all_eq_true.mp hAllPts sinp hsinp) iv hiv
        cases hm1 : iv.min with | none => simp [hm1] at h1 | some e₁ =>
        cases hm2 : iv.max with | none => simp [hm1, hm2] at h1 | some e₂ =>
        simp only [hm1, hm2, Bool.and_eq_true] at h1
        exact ⟨e₁, rfl, by rw [← exprBeq_eq_true_imp h1.1], h1.2⟩
      cases isPadded with
      | true =>
        simp only [↓reduceIte] at h
        cases hsi : sInps with
        | nil => simp [hsi] at h
        | cons s0 r0 =>
          cases r0 with
          | nil => simp [hsi] at h
          | cons s1 r1 =>
            cases r1 with
            | cons _ _ => simp [hsi] at h
            | nil =>
              simp only [hsi] at h
              cases hfb : spec.findBuffer? s0.orig.buffer with
              | none => simp [hfb] at h
              | some sb =>
                simp only [hfb] at h
                by_cases hLenEq : s0.bounds.length = sb.dims.length
                · simp only [hLenEq, beq_self_eq_true, Bool.not_true, Bool.false_eq_true,
                    ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at h
                  rcases h with ⟨rfl, rfl⟩
                  subst hsi
                  refine ⟨hwf₁, hext₁, rfl, hLenInps, hInpsP, ⟨rfl, rfl, by simp [exprMentionsVarList]⟩,
                    fun _ _ _ hc => by simp at hc, ?_⟩
                  intro c' p' hck; simp only [FuncKind.copy.injEq] at hck; rcases hck with ⟨_, rfl⟩
                  exact ⟨hPtsOk, fun _ => ⟨s0, s1, sb, rfl, hfb, hLenEq⟩, fun hf' => by simp at hf'⟩
                · have hne : (s0.bounds.length == sb.dims.length) = false := beq_false_of_ne hLenEq
                  simp [hne] at h
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at h
        cases hfOut : f.outputs with
        | nil => simp [hfOut] at h
        | cons o rOut =>
          cases rOut with
          | cons _ _ => simp [hfOut] at h
          | nil =>
            simp only [hfOut] at h
            by_cases hoExt : o.buffer ∈ spec.outputs
            · simp only [hoExt, ↓reduceIte] at h
              split at h
              · simp at h
              · rename_i hRankNotF
                cases hfbO : spec.findBuffer? o.buffer with
                | none => simp [hfbO] at h
                | some db =>
                  simp only [hfbO] at h
                  cases hCov : classifyExtOutputCopy o db.dims.length (sInps.map SanitizedFuncInput.toFuncInput) with
                  | none => simp [hCov] at h
                  | some cov =>
                    simp only [hCov, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
                    refine ⟨hwf₁, hext₁, rfl, hLenInps, hInpsP, ⟨rfl, rfl, by simp [exprMentionsVarList]⟩,
                      fun _ _ _ hc => by simp at hc, ?_⟩
                    intro c' p' hck; simp only [FuncKind.copy.injEq] at hck; rcases hck with ⟨_, rfl⟩
                    refine ⟨hPtsOk, fun hf' => by simp at hf', fun _ o' db' ho' _ hdb' => ?_⟩
                    simp only [List.cons.injEq, and_true] at ho'; subst ho'
                    rw [hfbO] at hdb'; simp only [Option.some.injEq] at hdb'; subst hdb'
                    refine ⟨?_, cov, rfl, hCov⟩
                    have hAll : (sInps.all fun sinp => match spec.findBuffer? sinp.orig.buffer with
                        | some ib => sinp.bounds.length == ib.dims.length | none => false) = true := by
                      cases h0 : (sInps.all fun sinp => match spec.findBuffer? sinp.orig.buffer with
                        | some ib => sinp.bounds.length == ib.dims.length | none => false) with
                      | true => rfl
                      | false => simp [h0] at hRankNotF
                    intro sinp hsinp ib hib
                    have h1 := List.all_eq_true.mp hAll sinp hsinp
                    rw [hib] at h1; exact beq_iff_eq.mp h1
            · simp only [hoExt, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
              refine ⟨hwf₁, hext₁, rfl, hLenInps, hInpsP, ⟨rfl, rfl, by simp [exprMentionsVarList]⟩,
                fun _ _ _ hc => by simp at hc, ?_⟩
              intro c' p' hck; simp only [FuncKind.copy.injEq] at hck; rcases hck with ⟨_, rfl⟩
              refine ⟨hPtsOk, fun hf' => by simp at hf', fun _ o' _ ho' hoMem _ => ?_⟩
              simp only [List.cons.injEq, and_true] at ho'; subst ho'
              exact absurd hoMem hoExt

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
  | [], san, san', sfs, hwf, _, _, h => by
    simp only [sanitizeFuncs, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, rfl, fun _ _ _ h1 => by simp at h1⟩
  | f :: rest, san, san', sfs, hwf, hInit, hFs, h => by
    simp only [sanitizeFuncs, bind, Except.bind] at h
    cases h1 : sanitizeFuncRaw spec san f with | error _ => simp [h1] at h | ok p₁ =>
    rcases p₁ with ⟨sf, san₁⟩; simp only [h1] at h
    cases h2 : sanitizeFuncs spec san₁ rest with | error _ => simp [h2] at h | ok p₂ =>
    rcases p₂ with ⟨rs, san₂⟩
    simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
    obtain ⟨hwf₁, hext₁, hOrig, hLenI, hInpsP, hScSafe, hCallP, hCopyP⟩ :=
      sanitizeFuncRaw_props hv hwf hInit (hFs f List.mem_cons_self) h1
    obtain ⟨hwf₂, hext₂, hLenR, hMapR, hRestP⟩ :=
      sanitizeFuncs_props hv hwf₁ (hext₁.init_eq.trans hInit)
        (fun g hg => hFs g (List.mem_cons_of_mem _ hg)) h2
    refine ⟨hwf₂, hext₁.trans hext₂, by simp [hLenR], by simp [hOrig, hMapR], ?_⟩
    intro j sf' f' hgj hgf
    cases j with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hgj hgf; subst hgj; subst hgf
      refine ⟨hOrig, hLenI, ?_, ?_, ?_, hCopyP⟩
      · intro i sinp inp hgi hgo
        obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13⟩ := hInpsP i sinp inp hgi hgo
        refine ⟨p1, p2, p3, p4, p5, p6, ?_, ?_, ?_, ?_,
          fun hExtFull hSound => p11 (hext₂.trans hExtFull) hSound,
          fun hExtFull hSound => p12 (hext₂.trans hExtFull) hSound,
          fun hExtFull hSound hDim => p13 (hext₂.trans hExtFull) hSound hDim⟩
        · intro iv hiv; obtain ⟨a, b⟩ := p7 iv hiv
          exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
            fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
        · intro iv hiv; obtain ⟨a, b⟩ := p8 iv hiv
          exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
            fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
        · intro iv hiv; obtain ⟨a, b⟩ := p9 iv hiv
          exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩,
            fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
              exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
                hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩⟩
        · obtain ⟨hp, hnb, hvs⟩ := p10
          exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
            exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
              hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩
      · obtain ⟨hp, hnb, hvs⟩ := hScSafe
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm
          exact ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe,
            hSrc.imp id (fun ⟨r, hr⟩ => ⟨r, hext₂.repl_sub _ hr⟩)⟩⟩
      · intro opId sc at' hck
        obtain ⟨hl, hev⟩ := hCallP opId sc at' hck
        exact ⟨hl, fun hExtFull hSound => hev (hext₂.trans hExtFull) hSound⟩
    | succ j' =>
      simp only [List.getElem?_cons_succ] at hgj hgf
      obtain ⟨r1, r2, r3, r4, r5, r6⟩ := hRestP j' sf' f' hgj hgf
      refine ⟨r1, r2, ?_, ?_, r5, r6⟩
      · intro i sinp inp hgi hgo
        obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13⟩ := r3 i sinp inp hgi hgo
        refine ⟨p1, p2, p3, p4, p5, p6, ?_, ?_, ?_, ?_, p11, p12, ?_⟩
        · intro iv hiv; obtain ⟨a, b⟩ := p7 iv hiv
          exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩,
            fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩⟩
        · intro iv hiv; obtain ⟨a, b⟩ := p8 iv hiv
          exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hvs'⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hvs'⟩⟩,
            fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hvs'⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hvs'⟩⟩⟩
        · intro iv hiv; obtain ⟨a, b⟩ := p9 iv hiv
          exact ⟨fun e he => by obtain ⟨hp, hnb, hvs⟩ := a e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hvs'⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hvs'⟩⟩,
            fun e he => by obtain ⟨hp, hnb, hvs⟩ := b e he; exact ⟨hp, hnb, fun v hvm => by
              obtain ⟨hLt, hNe, hvs'⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hvs'⟩⟩⟩
        · obtain ⟨hp, hnb, hvs⟩ := p10
          exact ⟨hp, hnb, fun v hvm => by
            obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩
        · intro fnEnv sanFull rootEnv sanEnv curEnv dimBounds hExtFull hSound hDimLoc
          exact p13 hExtFull hSound (fun v hv' => by
            rw [hext₁.init_eq, hext₁.ext_eq]; exact hDimLoc v hv')
      · obtain ⟨hp, hnb, hvs⟩ := r4
        exact ⟨hp, hnb, fun v hvm => by
          obtain ⟨hLt, hNe, hSrc⟩ := hvs v hvm; exact ⟨hLt, hext₁.ext_eq ▸ hNe, hSrc⟩⟩

/-! ### Section 2: General `foldlM` Induction & Root Bounds Certification -/

theorem foldlM_except_inv {α β ε : Type} {f : β → α → Except ε β}
    {P : List α → β → Prop} :
    ∀ (xs : List α) (init res : β),
      P [] init →
      (∀ (done : List α) (a : α) (rem : List α) (s s' : β),
        xs = done ++ a :: rem → P done s → f s a = .ok s' → P (done ++ [a]) s') →
      xs.foldlM f init = .ok res →
      P xs res
  | [], init, res, hInit, _, hRun => by
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at hRun
    subst hRun; exact hInit
  | x :: rest, init, res, hInit, hStep, hRun => by
    simp only [List.foldlM_cons, bind, Except.bind] at hRun
    cases hx : f init x with
    | error _ => simp [hx] at hRun
    | ok mid =>
      simp only [hx] at hRun
      have hMid : P [x] mid := hStep [] x rest init mid rfl hInit hx
      have hSub := foldlM_except_inv (P := fun done s => P (x :: done) s)
        rest mid res hMid
        (fun done a rem s s' heq hd hs => by
          have h1 : x :: rest = (x :: done) ++ a :: rem := by simp [heq]
          simpa using hStep (x :: done) a rem s s' h1 hd hs)
        hRun
      exact hSub

theorem foldl_inv {α β : Type} {f : β → α → β} {P : List α → β → Prop} :
    ∀ (xs : List α) (init : β),
      P [] init →
      (∀ (done : List α) (a : α) (rem : List α) (s : β),
        xs = done ++ a :: rem → P done s → P (done ++ [a]) (f s a)) →
      P xs (xs.foldl f init)
  | [], init, hInit, _ => hInit
  | x :: rest, init, hInit, hStep => by
    simp only [List.foldl_cons]
    have hMid : P [x] (f init x) := hStep [] x rest init rfl hInit
    exact foldl_inv (P := fun done s => P (x :: done) s)
      rest (f init x) hMid
      (fun done a rem s heq hd => by
        have h1 : x :: rest = (x :: done) ++ a :: rem := by simp [heq]
        simpa using hStep (x :: done) a rem s h1 hd)

theorem unslicedDim_eq_of_isSome_eq :
    ∀ {s₁ s₂ : List (Option Expr)},
      s₁.length = s₂.length →
      (∀ d : Nat, (s₁[d]?.bind id).isSome = (s₂[d]?.bind id).isSome) →
      ∀ d : Nat, unslicedDim s₁ d = unslicedDim s₂ d := by
  intro s₁ s₂ hlen his d
  unfold unslicedDim
  suffices ∀ (k : Nat) (xs ys : List (Option Expr)) (od : Nat),
      xs.length = ys.length →
      (∀ i : Nat, (xs[i]?.bind id).isSome = (ys[i]?.bind id).isSome) →
      (xs.zipIdx k).foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) od =
      (ys.zipIdx k).foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) od from
    this 0 s₁ s₂ d hlen his
  intro k xs
  induction xs generalizing k with
  | nil =>
    intro ys od hl _
    cases ys with | nil => rfl | cons _ _ => simp at hl
  | cons x rx ih =>
    intro ys od hl hi
    cases ys with
    | nil => simp at hl
    | cons y ry =>
      have h0 : x.isSome = y.isSome := by simpa using hi 0
      simp only [List.zipIdx_cons, List.foldl_cons, h0]
      exact ih (k + 1) ry _ (by simpa using hl) (fun i => by simpa using hi (i + 1))

/-- Dimension-wise symbolic-to-concrete monotonicity predicate against a concrete `Box`. -/
def BoxDimSub (fnEnv : PureExprEnv) (env : Env) (symBox : BoxExpr) (concBox : Box) : Prop :=
  symBox.length = concBox.length ∧
  ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
    symBox[d]? = some siv → concBox[d]? = some civ →
    ∃ oi, evalPureInterval fnEnv env siv = .ok oi ∧
      OptIntervalSubset oi (some civ.min, some civ.max)

theorem boxDimSub_emptyReplicate (fnEnv : PureExprEnv) (env : Env) (concBox : Box) :
    BoxDimSub fnEnv env (List.replicate concBox.length emptyIntervalExpr) concBox := by
  refine ⟨by simp, fun d siv civ hsiv _ => ?_⟩
  have hlt : d < concBox.length := by
    have := (List.getElem?_eq_some_iff.mp hsiv).1; simpa using this
  rw [List.getElem?_replicate] at hsiv
  simp only [hlt, ↓reduceIte, Option.some.injEq] at hsiv; subst hsiv
  refine ⟨(some 1, some 0), ?_, Or.inl ⟨1, 0, rfl, rfl, by omega⟩⟩
  exact (evalPureInterval_iff ..).mpr ⟨evalPureInt_const fnEnv env 1, evalPureInt_const fnEnv env 0⟩

theorem boxDimSub_boxUnion {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr} {conc : Box}
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (ha : BoxDimSub fnEnv env a conc) (hb : BoxDimSub fnEnv env b conc) :
    BoxDimSub fnEnv env (boxUnion a b) conc := by
  refine ⟨by simp [boxUnion, ha.1, hb.1], boxUnion_mono_bounded haS hbS ha.2 hb.2⟩

theorem boxDimSub_boxIntersect {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr} {conc : Box}
    (hbS : BoxSafe (fun _ => True) b)
    (ha : BoxDimSub fnEnv env a conc) (hb : BoxDimSub fnEnv env b conc) :
    BoxDimSub fnEnv env (boxIntersect a b) conc := by
  refine ⟨by simp [boxIntersect, ha.1, hb.1], boxIntersect_mono_bounded hbS ha.2 hb.2⟩

theorem boxDimSub_padBoxEmpty {fnEnv : PureExprEnv} {env : Env} {a : BoxExpr} {conc : Box}
    (hLen : a.length ≤ conc.length)
    (ha : ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
      a[d]? = some siv → conc[d]? = some civ →
      ∃ oi, evalPureInterval fnEnv env siv = .ok oi ∧
        OptIntervalSubset oi (some civ.min, some civ.max)) :
    BoxDimSub fnEnv env (padBoxEmpty conc.length a) conc := by
  refine ⟨padBoxEmpty_length conc.length a, fun d siv civ hsiv hciv => ?_⟩
  unfold padBoxEmpty at hsiv
  split at hsiv
  · by_cases hda : d < a.length
    · rw [List.getElem?_append_left hda] at hsiv
      exact ha d siv civ hsiv hciv
    · have hge : a.length ≤ d := Nat.le_of_not_lt hda
      rw [List.getElem?_append_right hge, List.getElem?_replicate] at hsiv
      have hlt : d - a.length < conc.length - a.length := by
        have := (List.getElem?_eq_some_iff.mp hciv).1; omega
      simp only [hlt, ↓reduceIte, Option.some.injEq] at hsiv; subst hsiv
      refine ⟨(some 1, some 0), ?_, Or.inl ⟨1, 0, rfl, rfl, by omega⟩⟩
      exact (evalPureInterval_iff ..).mpr ⟨evalPureInt_const fnEnv env 1, evalPureInt_const fnEnv env 0⟩
  · have hEq : a.length = conc.length := by omega
    rw [List.getElem?_take] at hsiv
    have hlt : d < conc.length := (List.getElem?_eq_some_iff.mp hciv).1
    simp only [hlt, ↓reduceIte] at hsiv
    exact ha d siv civ hsiv hciv

theorem boxDimSub_bounded_eval {fnEnv : PureExprEnv} {env : Env} {symBox : BoxExpr} {concBox : Box}
    (hBnd : isBoundedBox symBox = true) (hSub : BoxDimSub fnEnv env symBox concBox) :
    ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
      symBox[d]? = some siv → concBox[d]? = some civ →
      ∃ lo hi, evalPureInterval fnEnv env siv = .ok (some lo, some hi) ∧
        OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max) := by
  intro d siv civ hsiv hciv
  obtain ⟨oi, hev, hsub⟩ := hSub.2 d siv civ hsiv hciv
  have hb := List.all_eq_true.mp hBnd siv (List.mem_of_getElem? hsiv)
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hb
  rcases hb with ⟨⟨la, hla⟩, ⟨ha, hha⟩⟩
  rcases oi with ⟨o1, o2⟩
  rw [evalPureInterval_iff] at hev
  cases o1 with
  | none => simp [hla, OptEndpointEval] at hev
  | some lo =>
    cases o2 with
    | none => simp [hha, OptEndpointEval] at hev
    | some hi => exact ⟨lo, hi, (evalPureInterval_iff ..).mpr hev, hsub⟩

/-- Helper: `Sanitizer.EnvSoundAt` at `locals = []` weakens to any `locals` disjoint from `externalSyms`. -/
theorem envSoundAt_weaken_locals {fnEnv : PureExprEnv} {san : Sanitizer}
    {rootEnv sanEnv : Env} {locals : List Var}
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hDisj : ∀ x ∈ san.externalSyms, x ∉ locals) :
    san.EnvSoundAt fnEnv locals rootEnv sanEnv sanEnv :=
  ⟨hSound.1, hDisj, hSound.2.2.1, fun v hv _ => hSound.2.2.2.1 v hv (by simp), hSound.2.2.2.2⟩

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
  have hHeadOut : ∃ o0, sf.orig.outputs.head? = some o0 ∧ o0 ∈ sf.orig.outputs := by
    cases ho : sf.orig.outputs with
    | nil => exact absurd ho (hv.funcs_outputs_nonempty sf.orig hfMem)
    | cons o0 _ => exact ⟨o0, rfl, List.mem_cons_self⟩
  obtain ⟨o0, ho0Head, ho0Mem⟩ := hHeadOut
  have hOutDimsEq : outDims = o0.dims := by simp [outDims, ho0Head]
  have hOutDisj : ∀ x ∈ san.externalSyms, x ∉ outDims := by
    intro x hx hmem
    rw [hOutDimsEq] at hmem
    obtain ⟨_, _, _, hdvNot, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o0 ho0Mem
    rw [hExt] at hx
    rcases List.mem_append.mp hx with hIn | hOut
    · exact (hdvNot x hmem).1 hIn
    · exact (hdvNot x hmem).2.1 hOut
  have hSoundOut : san.EnvSoundAt fnEnv outDims rootEnv sanEnv sanEnv :=
    envSoundAt_weaken_locals hSound hOutDisj
  have hDimEq : collectOutputDimBounds sf.toFunc sinp.toFuncInput.outputSlice concOutBoxes =
      collectOutputDimBounds sf.orig sinp.orig.outputSlice concOutBoxes := by
    unfold collectOutputDimBounds SanitizedFunc.toFunc SanitizedFuncInput.toFuncInput
    have hU : ∀ d : Nat, unslicedDim sinp.outputSlice d = unslicedDim sinp.orig.outputSlice d :=
      unslicedDim_eq_of_isSome_eq hLenOS hShapeOS
    dsimp only
    simp only [hU]
  have hDimLoc : ∀ v, (collectOutputDimBounds sf.orig sinp.orig.outputSlice concOutBoxes v).isSome = true →
      v ∈ outDims ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms := by
    intro v hSome
    have hKeyMem : ∃ o ∈ sf.orig.outputs, v ∈ o.dims := by
      unfold collectOutputDimBounds at hSome
      suffices ∀ (ps : List (FuncOutput × Box)) (m : Var → Option Interval),
          (∀ p ∈ ps, p.1 ∈ sf.orig.outputs) →
          ((m v).isSome = true → ∃ o ∈ sf.orig.outputs, v ∈ o.dims) →
          (((ps.foldl (fun m (o, ob) =>
            (o.dims.zipIdx).foldl (fun m' (dv, d) =>
              match ob[unslicedDim sinp.orig.outputSlice d]? with
              | some iv => fun w => if w == dv then some (match m' dv with | some prev => Interval.union prev iv | none => iv) else m' w
              | none => m') m) m) v).isSome = true →
            ∃ o ∈ sf.orig.outputs, v ∈ o.dims) by
        exact this (sf.orig.outputs.zip concOutBoxes) (fun _ => none)
          (fun p hp => (List.of_mem_zip hp).1) (by simp) hSome
      intro ps
      induction ps with
      | nil => intro m _ hm h; exact hm h
      | cons p rest ih =>
        intro m hps hm h
        apply ih _ (fun q hq => hps q (List.mem_cons_of_mem _ hq)) _ h
        have hpMem : p.1 ∈ sf.orig.outputs := hps p List.mem_cons_self
        suffices ∀ (ds : List (Var × Nat)) (m0 : Var → Option Interval),
            (∀ q ∈ ds, q.1 ∈ p.1.dims) →
            ((m0 v).isSome = true → ∃ o ∈ sf.orig.outputs, v ∈ o.dims) →
            (((ds.foldl (fun m' (dv, d) =>
              match p.2[unslicedDim sinp.orig.outputSlice d]? with
              | some iv => fun w => if w == dv then some (match m' dv with | some prev => Interval.union prev iv | none => iv) else m' w
              | none => m') m0) v).isSome = true →
              ∃ o ∈ sf.orig.outputs, v ∈ o.dims) by
          apply this (p.1.dims.zipIdx) m _ hm
          intro q hq; obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hq
          have hk' : k < p.1.dims.length := by simpa using hk
          rw [List.getElem_zipIdx] at hget; rw [← hget]; exact List.getElem_mem hk'
        intro ds
        induction ds with
        | nil => intro m0 _ hm0 h0; exact hm0 h0
        | cons q qs ihq =>
          intro m0 hds hm0 h0
          rcases q with ⟨dv, d⟩; simp only [List.foldl_cons] at h0
          apply ihq _ (fun z hz => hds z (List.mem_cons_of_mem _ hz)) _ h0
          cases p.2[unslicedDim sinp.orig.outputSlice d]? with
          | none => exact hm0
          | some iv =>
            intro hvS
            by_cases hvd : v = dv
            · subst hvd; exact ⟨p.1, hpMem, hds (v, d) List.mem_cons_self⟩
            · have hne : (v == dv) = false := beq_false_of_ne hvd
              simp only [hne, Bool.false_eq_true, ↓reduceIte] at hvS; exact hm0 hvS
    obtain ⟨o, hoMem, hvInO⟩ := hKeyMem
    have hvInO0 : v ∈ o0.dims := hv.funcs_dims_homog sf.orig hfMem o0 ho0Mem o hoMem v hvInO
    have hvOutDims : v ∈ outDims := hOutDimsEq ▸ hvInO0
    have hvNotExt : v ∉ san.externalSyms := fun hmem => hOutDisj v hmem hvOutDims
    have hvLt : v.id < san.initVarId := by
      have hfLe := mem_funcs_le_specMaxVarId hfMem
      have hoLe : funcOutputMaxVarId o0 ≤ funcMaxVarId sf.orig := by
        unfold funcMaxVarId
        exact Nat.le_trans (foldl_max_mem_le funcOutputMaxVarId ho0Mem)
          (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))
      have hdLe : v.id ≤ funcOutputMaxVarId o0 := by
        unfold funcOutputMaxVarId
        exact foldl_max_mem_le (·.id) hvInO0
      rw [hInit, hv.nextVarId_eq]; unfold LoopNest.size; omega
    exact ⟨hvOutDims, hvLt, hvNotExt⟩
  have hCropStep : ∀ (d : Nat) (base : Option Int × Option Int),
      (match sinp.inputCrop[d]? with
       | some ic =>
         if ic.min.isSome || ic.max.isSome then do
           let cLo ← match ic.min with | some e => do let v ← evalPureInt fnEnv sanEnv e; .ok (some v) | none => .ok none
           let cHi ← match ic.max with | some e => do let v ← evalPureInt fnEnv sanEnv e; .ok (some v) | none => .ok none
           .ok (optIntervalIntersect base (cLo, cHi))
         else .ok base
       | none => .ok base) =
      (match sinp.orig.inputCrop[d]? with
       | some ic =>
         if ic.min.isSome || ic.max.isSome then do
           let cLo ← match ic.min with | some e => do let v ← evalPureInt fnEnv rootEnv e; .ok (some v) | none => .ok none
           let cHi ← match ic.max with | some e => do let v ← evalPureInt fnEnv rootEnv e; .ok (some v) | none => .ok none
           .ok (optIntervalIntersect base (cLo, cHi))
         else .ok base
       | none => .ok base) := by
    intro d base
    by_cases hlt : d < sinp.inputCrop.length
    · have hltO : d < sinp.orig.inputCrop.length := by omega
      have h1 : sinp.inputCrop[d]? = some sinp.inputCrop[d] := List.getElem?_eq_getElem hlt
      have h2 : sinp.orig.inputCrop[d]? = some sinp.orig.inputCrop[d] := List.getElem?_eq_getElem hltO
      obtain ⟨hMinSh, hMaxSh, hEvIv⟩ := hICGetEq d _ _ h1 h2
      rw [h1, h2]
      dsimp only
      rw [hMinSh, hMaxSh]
      by_cases hnt : (sinp.orig.inputCrop[d].min.isSome || sinp.orig.inputCrop[d].max.isSome) = true
      · simp only [hnt, ↓reduceIte]
        have hEqEval : ∀ (env : Env) (ic : IntervalExpr),
            (do let cLo ← match ic.min with | some e => do let v ← evalPureInt fnEnv env e; .ok (some v) | none => .ok none
                let cHi ← match ic.max with | some e => do let v ← evalPureInt fnEnv env e; .ok (some v) | none => .ok none
                .ok (optIntervalIntersect base (cLo, cHi))) =
            (do let pair ← evalPureInterval fnEnv env ic; .ok (optIntervalIntersect base pair)) := by
          intro env ic; unfold evalPureInterval
          cases ic.min with
          | none =>
            cases ic.max with
            | none => rfl
            | some e2 => simp only [bind, Except.bind, Except.map]; cases evalPureInt fnEnv env e2 <;> rfl
          | some e1 =>
            cases ic.max with
            | none => simp only [bind, Except.bind, Except.map]; cases evalPureInt fnEnv env e1 <;> rfl
            | some e2 =>
              simp only [bind, Except.bind, Except.map]
              cases evalPureInt fnEnv env e1 <;> cases evalPureInt fnEnv env e2 <;> rfl
        rw [hEqEval sanEnv _, hEqEval rootEnv _, hEvIv]
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte]
    · have hge : sinp.inputCrop.length ≤ d := Nat.le_of_not_lt hlt
      have hgeO : sinp.orig.inputCrop.length ≤ d := by omega
      rw [List.getElem?_eq_none hge, List.getElem?_eq_none hgeO]
  have hMapMEq : ∀ {α β γ ε : Type} {f₁ : α → Except ε γ} {f₂ : β → Except ε γ}
      (xs : List α) (ys : List β),
      xs.length = ys.length →
      (∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → f₁ a = f₂ b) →
      xs.mapM f₁ = ys.mapM f₂ := by
    intro α β γ ε f₁ f₂ xs
    induction xs with
    | nil => intro ys hl _; cases ys with | nil => rfl | cons _ _ => simp at hl
    | cons x rx ih =>
      intro ys hl heq
      cases ys with
      | nil => simp at hl
      | cons y ry =>
        have h0 := heq 0 x y rfl rfl
        have hr := ih ry (by simpa using hl) (fun i a b ha hb => heq (i + 1) a b (by simpa using ha) (by simpa using hb))
        simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure, h0, hr]
  unfold evalFuncInputBounds at hConc ⊢
  rw [hDimEq]
  rw [← hConc]
  apply hMapMEq
  · simp [SanitizedFuncInput.toFuncInput, hLenB]
  · intro i p1 p2 hp1 hp2
    have hlt1 : i < sinp.bounds.length := by
      have := (List.getElem?_eq_some_iff.mp hp1).1; simpa [SanitizedFuncInput.toFuncInput] using this
    have hlt2 : i < sinp.orig.bounds.length := by omega
    simp only [SanitizedFuncInput.toFuncInput, List.getElem?_zipIdx,
      List.getElem?_eq_getElem hlt1, List.getElem?_eq_getElem hlt2, Nat.zero_add,
      Option.map_some, Option.some.injEq] at hp1 hp2
    subst hp1; subst hp2
    have hIB := hEvIB hSoundOut hDimLoc i sinp.bounds[i] sinp.orig.bounds[i]
      (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
    simp only [bind, Except.bind, hIB]
    cases evalIntervalBounds fnEnv rootEnv (collectOutputDimBounds sf.orig sinp.orig.outputSlice concOutBoxes) sinp.orig.bounds[i] with
    | error _ => rfl
    | ok base => exact hCropStep i base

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
    sanFuncs.find? (fun x => x.orig.id == fid) = some sf ↔ sf ∈ sanFuncs ∧ sf.orig.id = fid := by
  constructor
  · intro h
    have hp := List.find?_some h
    exact ⟨List.mem_of_find?_eq_some h, beq_iff_eq.mp hp⟩
  · rintro ⟨hmem, rfl⟩
    cases h : sanFuncs.find? (fun x => x.orig.id == sf.orig.id) with
    | none => have := List.find?_eq_none.mp h sf hmem; simp at this
    | some sf' =>
      have hmem' := List.mem_of_find?_eq_some h
      have hp := List.find?_some h
      have hid : sf'.orig.id = sf.orig.id := beq_iff_eq.mp hp
      obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hmem
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmem'
      have hij : i = j := by
        by_contra hne
        have hpair := List.pairwise_iff_getElem.mp hsfr.nodup
        have hm1 : (sanFuncs.map (fun x => x.orig.id))[i]'(by simp [hi]) = sf.orig.id := by simp [hgi]
        have hm2 : (sanFuncs.map (fun x => x.orig.id))[j]'(by simp [hj]) = sf'.orig.id := by simp [hgj]
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · exact hpair i j (by simp [hi]) (by simp [hj]) hlt (by rw [hm1, hm2, hid])
        · exact hpair j i (by simp [hj]) (by simp [hi]) hgt (by rw [hm1, hm2, hid])
      subst hij; rw [← hgi, hgj]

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
  have hiO : i < sf.orig.inputs.length := by rw [← hsfr.inputs_len sf hsf]; exact hi
  obtain ⟨hOrig, _, _, _, _, hIC, hB⟩ :=
    hsfr.inputs_safe sf hsf i sinp sf.orig.inputs[i]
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
  have hAnc : spec.loops.Ancestor 0 r := LoopNest.root_ancestor hv.tree_wf hr
  obtain ⟨_, hICSafe, hBSafe⟩ := sanFunc_input_safe hsfr hsf hsinp
  have hICr : BoxSafe (OkVarAtScope spec sched san r) sinp.toFuncInput.inputCrop :=
    fun iv hiv =>
      let ⟨h1, h2⟩ := hICSafe iv hiv
      ⟨fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hAnc) (h1 e he),
       fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hAnc) (h2 e he)⟩
  apply computeInputBounds_safe hBoxes _ hICr
  intro iv hiv
  obtain ⟨h1, h2⟩ := hBSafe iv hiv
  exact ⟨fun e he =>
      let ⟨hp, hnb, hvs⟩ := h1 e he
      ⟨hp, hnb, fun v hvm _ => okVarAtScope_mono hAnc (hvs v hvm)⟩,
    fun e he =>
      let ⟨hp, hnb, hvs⟩ := h2 e he
      ⟨hp, hnb, fun v hvm _ => okVarAtScope_mono hAnc (hvs v hvm)⟩⟩

theorem boxSafe_true_of_okVar {okVar : Var → Prop} {box : BoxExpr} (h : BoxSafe okVar box) :
    BoxSafe (fun _ => True) box :=
  fun iv hiv =>
    let ⟨h1, h2⟩ := h iv hiv
    ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (h1 e he),
     fun e he => exprSafe_mono (fun _ _ => trivial) (h2 e he)⟩

theorem mapM_ok_iff_getElem {α β ε : Type} {g : α → Except ε β} :
    ∀ {xs : List α} {ys : List β},
      xs.mapM g = .ok ys →
      ys.length = xs.length ∧
      ∀ (i : Nat) (a : α), xs[i]? = some a → ∃ b, ys[i]? = some b ∧ g a = .ok b
  | [], ys, h => by simp [pure, Except.pure] at h; subst h; exact ⟨rfl, by simp⟩
  | x :: rest, ys, h => by
    simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
    cases hx : g x with | error _ => simp [hx] at h | ok b0 =>
    simp only [hx] at h
    cases hr : rest.mapM g with | error _ => simp [hr] at h | ok bs =>
    simp only [hr, Except.ok.injEq] at h; subst h
    obtain ⟨hl, hm⟩ := mapM_ok_iff_getElem hr
    refine ⟨by simp [hl], fun i a hi => ?_⟩
    cases i with
    | zero => simp at hi; subst hi; exact ⟨b0, rfl, hx⟩
    | succ i' => exact hm i' a (by simpa using hi)

theorem mapM_option_of_except {α β ε : Type} {f : α → Option β} {g : α → Except ε β}
    (hg : ∀ a b, g a = Except.ok b → f a = some b) :
    ∀ {xs : List α} {ys : List β}, xs.mapM g = Except.ok ys → xs.mapM f = some ys
  | [], ys, h => by simp [pure, Except.pure] at h; subst h; rfl
  | x :: rest, ys, h => by
    simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h ⊢
    cases hx : g x with | error _ => simp [hx] at h | ok b0 =>
    simp only [hx] at h
    cases hr : rest.mapM g with
    | error _ => simp [hr] at h
    | ok bs =>
      simp only [hr, Except.ok.injEq] at h; subst h
      rw [hg x b0 hx, mapM_option_of_except hg hr]; rfl

theorem mapM_option_getElem {α β : Type} {f : α → Option β} :
    ∀ {xs : List α} {ys : List β},
      xs.mapM f = some ys →
      ys.length = xs.length ∧
      ∀ (i : Nat) (a : α), xs[i]? = some a → ∃ b, ys[i]? = some b ∧ f a = some b
  | [], ys, h => by simp [pure] at h; subst h; exact ⟨rfl, by simp⟩
  | x :: rest, ys, h => by
    simp only [List.mapM_cons, bind, Option.bind, pure] at h
    cases hx : f x with | none => simp [hx] at h | some b0 =>
    simp only [hx] at h
    cases hr : rest.mapM f with | none => simp [hr] at h | some bs =>
    simp only [hr, Option.some.injEq] at h; subst h
    obtain ⟨hl, hm⟩ := mapM_option_getElem hr
    refine ⟨by simp [hl], fun i a hi => ?_⟩
    cases i with
    | zero => simp at hi; subst hi; exact ⟨b0, rfl, hx⟩
    | succ i' => exact hm i' a (by simpa using hi)

theorem mapM_option_congr {α β : Type} {f g : α → Option β} :
    ∀ {xs : List α}, (∀ a ∈ xs, f a = g a) → xs.mapM f = xs.mapM g
  | [], _ => rfl
  | x :: rest, h => by
    simp only [List.mapM_cons, h x List.mem_cons_self,
      mapM_option_congr (fun a ha => h a (List.mem_cons_of_mem _ ha))]

theorem getBoxAssoc_of_mem_nodup {m : List (Var × BoxExpr)} (hnd : (m.map Prod.fst).Nodup)
    {v : Var} {box : BoxExpr} (hmem : (v, box) ∈ m) :
    getBoxAssoc m v = some box := by
  induction m with
  | nil => simp at hmem
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    simp only [List.map_cons, List.nodup_cons] at hnd
    rcases List.mem_cons.mp hmem with heq | hr
    · simp only [Prod.mk.injEq] at heq; rcases heq with ⟨rfl, rfl⟩
      simp [getBoxAssoc]
    · have hne : k ≠ v := fun hk => hnd.1 (hk ▸ List.mem_map.mpr ⟨(v, box), hr, rfl⟩)
      have hbf : (k == v) = false := beq_false_of_ne hne
      simpa [getBoxAssoc, hbf] using ih hnd.2 hr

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
  have hOutsNodup : spec.outputs.Nodup := by
    have hnd := hv.ext_nodup
    exact (List.nodup_append.mp hnd).2.1
  have hExtNd : (extOutBoxes.map Prod.fst).Nodup := hExtOutMap ▸ hOutsNodup
  have hRootLt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  unfold computeRootBounds at hRun
  simp only [bind, Except.bind] at hRun
  cases hFold : sched.order.foldlM (rootPropagateFunc spec sanFuncs)
      (initConstRootBounds spec.buffers extOutBoxes, []) with
  | error _ => simp [hFold] at hRun
  | ok pFin =>
    rcases pFin with ⟨rBounds1, rReq1⟩
    simp only [hFold, Except.ok.injEq] at hRun
    -- 1. Properties of `initConstRootBounds`
    have hInitConst :
        (∀ v box, (v, box) ∈ extOutBoxes → getBoxAssoc (initConstRootBounds spec.buffers extOutBoxes) v = some box) ∧
        (∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb →
          getBoxAssoc (initConstRootBounds spec.buffers extOutBoxes) b.sym =
            some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩)) ∧
        (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc (initConstRootBounds spec.buffers extOutBoxes) b.sym = some box →
          box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true) ∧
        (∀ b ∈ spec.buffers, b.sym ∉ spec.outputs → b.constant.isNone = true →
          getBoxAssoc (initConstRootBounds spec.buffers extOutBoxes) b.sym = none) := by
      let PInit (done : List BufferExpr) (acc : List (Var × BoxExpr)) : Prop :=
        (∀ v box, (v, box) ∈ extOutBoxes → getBoxAssoc acc v = some box) ∧
        (∀ b ∈ done, ∀ cb, b.constant = some cb →
          getBoxAssoc acc b.sym = some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩)) ∧
        (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc acc b.sym = some box →
          box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true) ∧
        (∀ b ∈ spec.buffers, b.sym ∉ spec.outputs → (b.constant.isNone = true ∨ b ∉ done) →
          getBoxAssoc acc b.sym = none)
      suffices hRes : PInit spec.buffers (initConstRootBounds spec.buffers extOutBoxes) by
        obtain ⟨a, b, c, d⟩ := hRes
        exact ⟨a, b, c, fun x hx hno hnc => d x hx hno (Or.inl hnc)⟩
      unfold initConstRootBounds
      apply foldl_inv (P := PInit) spec.buffers extOutBoxes
      · refine ⟨fun v box hmem => getBoxAssoc_of_mem_nodup hExtNd hmem, by simp, ?_, ?_⟩
        · intro b hb box hget
          have hfind : ∃ p ∈ extOutBoxes, p.1 = b.sym ∧ p.2 = box := by
            unfold getBoxAssoc at hget
            cases hf : extOutBoxes.find? (fun p => p.1 == b.sym) with
            | none => simp [hf] at hget
            | some p =>
              simp only [hf, Option.map_some, Option.some.injEq] at hget
              have hp := List.find?_some hf
              exact ⟨p, List.mem_of_find?_eq_some hf, beq_iff_eq.mp hp, hget⟩
          rcases hfind with ⟨⟨v, bx⟩, hmem, hvb, rfl⟩
          obtain ⟨b', hfb', hlen, hbnd, hsf⟩ := hExtOutProps v bx hmem
          have hbEq : b' = b := by
            have := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
            have h1 := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hvb.symm⟩
            rw [hfb'] at h1; exact Option.some.inj h1
          subst hbEq; exact ⟨hlen, hsf, hbnd⟩
        · intro b _ hno _
          unfold getBoxAssoc
          cases hf : extOutBoxes.find? (fun p => p.1 == b.sym) with
          | none => rfl
          | some p =>
            have hmem := List.mem_of_find?_eq_some hf
            have hp := List.find?_some hf
            have heq : p.1 = b.sym := beq_iff_eq.mp hp
            have hInOut : b.sym ∈ spec.outputs := by
              rw [← hExtOutMap, ← heq]; exact List.mem_map.mpr ⟨p, hmem, rfl⟩
            exact absurd hInOut hno
      · intro done b rem acc hSplit ⟨h1, h2, h3, h4⟩
        have hbMem : b ∈ spec.buffers := by rw [hSplit]; simp
        have hbNotInDone : ∀ x ∈ done, x.sym ≠ b.sym := by
          intro x hx heq
          have hnd := hv.buf_syms_nodup
          rw [hSplit, List.map_append, List.map_cons, List.nodup_append] at hnd
          have h1' := List.mem_map.mpr ⟨x, hx, heq⟩
          exact hnd.2.2 b.sym h1' b.sym List.mem_cons_self rfl
        cases hcb : b.constant with
        | none =>
          refine ⟨h1, ?_, h3, ?_⟩
          · intro x hx cb hxcb
            rcases List.mem_append.mp hx with hxd | hx1
            · exact h2 x hxd cb hxcb
            · simp at hx1; subst hx1; simp [hcb] at hxcb
          · intro x hx hno hor
            apply h4 x hx hno
            rcases hor with hnc | hnd'
            · exact Or.inl hnc
            · exact Or.inr fun hxd => hnd' (List.mem_append_left _ hxd)
        | some cb =>
          set cbBox : BoxExpr := cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩
          have hcbSafe : BoxSafe (OkVarAtScope spec sched san 0) cbBox := by
            intro iv hiv; simp only [cbBox, List.mem_map] at hiv
            rcases hiv with ⟨d, _, rfl⟩
            exact ⟨fun e he => by simp at he; subst he; exact exprSafe_const _ _,
                   fun e he => by simp at he; subst he; exact exprSafe_const _ _⟩
          have hcbBnd : isBoundedBox cbBox = true := by
            unfold isBoundedBox; rw [List.all_eq_true]
            intro iv hiv; simp only [cbBox, List.mem_map] at hiv
            rcases hiv with ⟨d, _, rfl⟩; rfl
          have hcbLen : cbBox.length = b.dims.length := by
            simp [cbBox, hConstRank b hbMem cb hcb]
          refine ⟨?_, ?_, ?_, ?_⟩
          · intro v box hvmem
            have hvOut : v ∈ spec.outputs := by
              rw [← hExtOutMap]; exact List.mem_map.mpr ⟨(v, box), hvmem, rfl⟩
            have hne : v ≠ b.sym := by
              intro heq; subst heq
              obtain ⟨b', hfb', hnc', _⟩ := hv.outputs_valid b.sym hvOut
              have hbEq : b' = b := Option.some.inj (hfb'.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, rfl⟩))
              subst hbEq; simp [hcb] at hnc'
            rw [getBoxAssoc_set_ne _ _ hne]; exact h1 v box hvmem
          · intro x hx cb' hxcb
            rcases List.mem_append.mp hx with hxd | hx1
            · rw [getBoxAssoc_set_ne _ _ (hbNotInDone x hxd)]; exact h2 x hxd cb' hxcb
            · simp at hx1; subst hx1; rw [hcb] at hxcb; simp at hxcb; subst hxcb
              exact getBoxAssoc_set_self _ _ _
          · intro x hx box hget
            by_cases hxs : x.sym = b.sym
            · rw [hxs, getBoxAssoc_set_self] at hget; simp at hget; subst hget
              have hxEq : x = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hx, rfl⟩).symm.trans
                ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hxs.symm⟩))
              subst hxEq; exact ⟨hcbLen, hcbSafe, hcbBnd⟩
            · rw [getBoxAssoc_set_ne _ _ hxs] at hget; exact h3 x hx box hget
          · intro x hx hno hor
            have hne : x.sym ≠ b.sym := by
              intro heq
              have hxEq : x = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hx, rfl⟩).symm.trans
                ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, heq.symm⟩))
              subst hxEq
              rcases hor with hnc | hnd'
              · simp [hcb] at hnc
              · exact hnd' (List.mem_append_right _ List.mem_cons_self)
            rw [getBoxAssoc_set_ne _ _ hne]
            apply h4 x hx hno
            rcases hor with hnc | hnd'
            · exact Or.inl hnc
            · exact Or.inr fun hxd => hnd' (List.mem_append_left _ hxd)
    -- 2. Main invariant over `sched.order.foldlM`
    let PRoot (done : List FuncId) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop :=
      (∀ v box, (v, box) ∈ extOutBoxes → getBoxAssoc st.1 v = some box) ∧
      (∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb →
        getBoxAssoc st.1 b.sym = some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩)) ∧
      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.1 b.sym = some box →
        box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true) ∧
      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.2 b.sym = some box →
        box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧
        (b.sym ∉ spec.inputs → b.constant.isNone = true → isBoundedBox box = true)) ∧
      -- Every func `fid ∈ done` has all its outputs finalized in `st.1`.
      (∀ fid ∈ done, ∀ sf, sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
        (∀ o ∈ sf.orig.outputs, ∃ ob, getBoxAssoc st.1 o.buffer = some ob) ∧
        ∀ outBoxes, sf.orig.outputs.mapM (fun o => getBoxAssoc st.1 o.buffer) = some outBoxes →
          (∀ sinp ∈ sf.inputs, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
            let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
            (inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
              rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
              ∃ rqBox, getBoxAssoc st.2 inBuf.sym = some rqBox ∧
                ∀ fnEnv env, BoxEvalSub fnEnv env rawIn rqBox) ∧
            (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
              o.buffer ∈ spec.outputs →
              rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true)) ∧
          (∀ copyOp o ob padInp padBuf,
            sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
            sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf →
            padBuf.sym ∉ spec.inputs → padBuf.constant.isNone = true →
            ∃ rqPad, getBoxAssoc st.2 padBuf.sym = some rqPad ∧
              ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rqPad)) ∧
      -- For every func `fid ∈ done`, its internal outputs already equal `st.2` (or empty if no consumer).
      (∀ fid ∈ done, ∀ sf, sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
        ∀ o ∈ sf.orig.outputs, o.buffer ∉ spec.outputs →
          ∀ b, spec.findBuffer? o.buffer = some b →
            getBoxAssoc st.1 o.buffer = some ((getBoxAssoc st.2 o.buffer).getD (List.replicate b.dims.length emptyIntervalExpr))) ∧
      -- Any unconsumed buffer never enters `st.2`, and any unproduced non-ext/non-const buffer never enters `st.1`.
      (∀ v, (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ v) → getBoxAssoc st.2 v = none) ∧
      (∀ b ∈ spec.buffers, b.sym ∉ spec.outputs → b.constant.isNone = true →
        spec.findProducer? b.sym = none → getBoxAssoc st.1 b.sym = none)
    have hFoldInv : PRoot sched.order (rBounds1, rReq1) := by
      apply foldlM_except_inv (f := rootPropagateFunc spec sanFuncs) (P := PRoot) sched.order (initConstRootBounds spec.buffers extOutBoxes, []) (rBounds1, rReq1)
      · exact ⟨hInitConst.1, hInitConst.2.1, hInitConst.2.2.1, by simp [getBoxAssoc], by simp, by simp, fun _ _ => rfl, fun b hb hno hnc _ => hInitConst.2.2.2 b hb hno hnc⟩
      · intro done fid rem ⟨rb0, rq0⟩ ⟨rb2, rq2⟩ hSplit
          ⟨hExt0, hConst0, hRb0, hRq0, hDoneCov0, hDoneEq0, hUncon0, hUnprod0⟩ hStep
        have hFidNotInDone : fid ∉ done := by
          have hnd := hv.order_nodup; rw [hSplit, List.nodup_append] at hnd
          exact fun hm => hnd.2.2 fid hm fid List.mem_cons_self rfl
        -- Unpack `rootPropagateFunc`
        unfold rootPropagateFunc at hStep
        simp only [bind, Except.bind] at hStep
        cases hFindSf : sanFuncs.find? (fun x => x.orig.id == fid) with
        | none => simp [hFindSf] at hStep
        | some sf =>
          simp only [hFindSf] at hStep
          have hsfMem : sf ∈ sanFuncs := List.mem_of_find?_eq_some hFindSf
          have hpSf := List.find?_some hFindSf
          have hsfId : sf.orig.id = fid := beq_iff_eq.mp hpSf
          have hfMem : sf.orig ∈ spec.funcs := hsfr.mem_spec sf hsfMem
          -- Step A: finalizing internal outputs of `sf` into `rb1`
          split at hStep
          · simp at hStep
          · rename_i rb1 hOutFold
            split at hStep
            · simp at hStep
            · rename_i outBoxes hOutBoxes
              split at hStep
              · simp at hStep
              · rename_i rq1 hInFold
                · -- Helper: `sf`'s internal outputs are distinct from all `extOutBoxes`, constants, and `done` funcs' outputs!
                  have hOutNotConst : ∀ o ∈ sf.orig.outputs, ∀ b ∈ spec.buffers, b.constant.isSome = true → o.buffer ≠ b.sym :=
                    fun o ho b hb hcb heq => hv.buffers_disjoint_args_lets b hb |>.2.2 hcb sf.orig hfMem o ho heq
                  have hOutDisjDone : ∀ o ∈ sf.orig.outputs, ∀ fid' ∈ done, ∀ sf',
                      sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
                      ∀ o' ∈ sf'.orig.outputs, o'.buffer ≠ o.buffer := by
                    intro o ho fid' hfid' sf' hfsf' o' ho' heq
                    have hsf'Mem := List.mem_of_find?_eq_some hfsf'
                    have hpSf' := List.find?_some hfsf'
                    have hsf'Id : sf'.orig.id = fid' := beq_iff_eq.mp hpSf'
                    have hf'Eq : sf'.orig = sf.orig := Option.some.inj
                      (((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hsfr.mem_spec sf' hsf'Mem, o', ho', heq⟩).symm.trans
                        ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩))
                    have : fid' = fid := by rw [← hsf'Id, hf'Eq, hsfId]
                    exact hFidNotInDone (this ▸ hfid')
                  -- Helper: `sf`'s outputs are pairwise distinct (from `all_out_bufs_nodup`)
                  have hSfOutsNodup : (sf.orig.outputs.map (·.buffer)).Nodup := by
                    have hnd := hv.all_out_bufs_nodup
                    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hfMem
                    have hSplitF : spec.funcs = spec.funcs.take k ++ sf.orig :: spec.funcs.drop (k + 1) := by
                      conv_lhs => rw [← List.take_append_drop k spec.funcs]
                      rw [List.drop_eq_getElem_cons hk, hgk]
                    rw [hSplitF, List.flatMap_append, List.flatMap_cons] at hnd
                    exact (List.nodup_append.mp (List.nodup_append.mp hnd).2.1).1
                  -- Certify `hOutFold`
                  let POut (doneO : List FuncOutput) (rb : List (Var × BoxExpr)) : Prop :=
                    (∀ v, (∀ o ∈ doneO, o.buffer ∈ spec.outputs ∨ o.buffer ≠ v) → getBoxAssoc rb v = getBoxAssoc rb0 v) ∧
                    (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rb b.sym = some box →
                      box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true) ∧
                    (∀ o ∈ doneO, o.buffer ∉ spec.outputs →
                      ∃ bExpr, spec.findBuffer? o.buffer = some bExpr ∧
                        getBoxAssoc rb o.buffer =
                          some ((getBoxAssoc rq0 o.buffer).getD (List.replicate bExpr.dims.length emptyIntervalExpr)))
                  have hRb1Inv : POut sf.orig.outputs rb1 := by
                    refine foldlM_except_inv (P := POut) sf.orig.outputs rb0 rb1 ?_ ?_ hOutFold
                    · exact ⟨fun _ _ => rfl, hRb0, by simp⟩
                    · intro doneO o remO rbA rbB hSplitO ⟨hPres, hSafe, hDoneO⟩ hStepO
                      by_cases hoExt : o.buffer ∈ spec.outputs
                      · simp only [hoExt, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO
                        exact ⟨fun v hv => hPres v (fun x hx => hv x (List.mem_append_left _ hx)), hSafe,
                          fun x hx hxne => by
                            rcases List.mem_append.mp hx with h1 | h2
                            · exact hDoneO x h1 hxne
                            · simp at h2; subst h2; exact absurd hoExt hxne⟩
                      · simp only [hoExt, ↓reduceIte] at hStepO
                        cases hfb : spec.findBuffer? o.buffer with | none => simp [hfb] at hStepO | some bExpr =>
                        simp only [hfb] at hStepO
                        set reqBox := (getBoxAssoc rq0 o.buffer).getD (List.replicate bExpr.dims.length emptyIntervalExpr)
                        by_cases hBad : (reqBox.length != bExpr.dims.length || !isBoundedBox reqBox) = true
                        · simp [hBad] at hStepO
                        · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO
                          have hLenReq : reqBox.length = bExpr.dims.length := by
                            cases h0 : (reqBox.length != bExpr.dims.length) with
                            | true => simp [h0] at hBad
                            | false => simp only [bne_eq_false_iff_eq] at h0; exact h0
                          have hBndReq : isBoundedBox reqBox = true := by
                            cases h0 : isBoundedBox reqBox with
                            | true => rfl
                            | false => simp [h0] at hBad
                          have hbExprMem : bExpr ∈ spec.buffers ∧ bExpr.sym = o.buffer :=
                            (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                          have hSafeReq : BoxSafe (OkVarAtScope spec sched san 0) reqBox := by
                            cases hrq : getBoxAssoc rq0 o.buffer with
                            | none => simp [reqBox, hrq]; exact boxSafe_replicate_empty _
                            | some bx =>
                              simp only [reqBox, hrq, Option.getD_some]
                              exact (hRq0 bExpr hbExprMem.1 bx (hbExprMem.2 ▸ hrq)).2.1
                          have hoNotInDoneO : ∀ x ∈ doneO, x.buffer ≠ o.buffer := by
                            intro x hx heq
                            have hnd := hSfOutsNodup
                            rw [hSplitO, List.map_append, List.map_cons, List.nodup_append] at hnd
                            exact hnd.2.2 o.buffer (List.mem_map.mpr ⟨x, hx, heq⟩) o.buffer List.mem_cons_self rfl
                          refine ⟨?_, ?_, ?_⟩
                          · intro v hv
                            have hne : v ≠ o.buffer := by
                              rcases hv o (List.mem_append_right _ List.mem_cons_self) with h1 | h2
                              · exact absurd h1 hoExt
                              · exact Ne.symm h2
                            rw [getBoxAssoc_set_ne _ _ hne]
                            exact hPres v (fun x hx => hv x (List.mem_append_left _ hx))
                          · intro b hb bx hget
                            by_cases hbs : b.sym = o.buffer
                            · rw [hbs, getBoxAssoc_set_self] at hget; simp at hget; subst hget
                              have hbEq : b = bExpr := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                                ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbExprMem.1, hbExprMem.2.trans hbs.symm⟩))
                              subst hbEq; exact ⟨hLenReq, hSafeReq, hBndReq⟩
                            · rw [getBoxAssoc_set_ne _ _ hbs] at hget; exact hSafe b hb bx hget
                          · intro x hx hxne
                            rcases List.mem_append.mp hx with hxd | hx1
                            · obtain ⟨bX, hfbX, hgetX⟩ := hDoneO x hxd hxne
                              exact ⟨bX, hfbX, by rw [getBoxAssoc_set_ne _ _ (hoNotInDoneO x hxd)]; exact hgetX⟩
                            · simp at hx1; subst hx1
                              exact ⟨bExpr, hfb, getBoxAssoc_set_self _ _ _⟩
                  obtain ⟨hRb1Pres, hRb1Safe, hRb1Done⟩ := hRb1Inv
                  -- `rb1` preserves `extOutBoxes`, constants, and `done` funcs' outputs!
                  have hRb1PresExt : ∀ v box, (v, box) ∈ extOutBoxes → getBoxAssoc rb1 v = some box := by
                    intro v box hmem
                    have hvOut : v ∈ spec.outputs := by
                      rw [← hExtOutMap]; exact List.mem_map.mpr ⟨(v, box), hmem, rfl⟩
                    rw [hRb1Pres v (fun o _ => if hEq : o.buffer = v then Or.inl (hEq ▸ hvOut) else Or.inr hEq)]
                    exact hExt0 v box hmem
                  have hRb1PresConst : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb →
                      getBoxAssoc rb1 b.sym = some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩) := by
                    intro b hb cb hcb
                    rw [hRb1Pres b.sym (fun o ho => Or.inr (hOutNotConst o ho b hb (by simp [hcb])))]
                    exact hConst0 b hb cb hcb
                  have hRb1PresDoneOut : ∀ fid' ∈ done, ∀ sf',
                      sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
                      ∀ o' ∈ sf'.orig.outputs, getBoxAssoc rb1 o'.buffer = getBoxAssoc rb0 o'.buffer := by
                    intro fid' hfid' sf' hfsf' o' ho'
                    exact hRb1Pres o'.buffer (fun o ho => Or.inr (Ne.symm (hOutDisjDone o ho fid' hfid' sf' hfsf' o' ho')))
                  -- `outBoxes` properties
                  have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc rb1 o.buffer) = some outBoxes :=
                    mapM_option_of_except (fun o ob ho => by
                      cases h0 : getBoxAssoc rb1 o.buffer with
                      | none => simp [h0] at ho
                      | some b => simp only [h0, Except.ok.injEq] at ho; subst ho; rfl) hOutBoxes
                  have hOutBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec sched san 0) ob := by
                    intro ob hob
                    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hob
                    obtain ⟨hLenOB, hMapOB⟩ := mapM_option_getElem hOutBoxesOpt
                    have hkO : k < sf.orig.outputs.length := by omega
                    obtain ⟨ob', hob', hget⟩ := hMapOB k sf.orig.outputs[k] (List.getElem?_eq_getElem hkO)
                    rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hob'; subst hob'
                    obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hkO)
                    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                    exact (hRb1Safe b hbMem.1 ob (hbMem.2 ▸ hget)).2.1
                  have hOutBoxesBnd : ∀ ob ∈ outBoxes, isBoundedBox ob = true := by
                    intro ob hob
                    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hob
                    obtain ⟨hLenOB, hMapOB⟩ := mapM_option_getElem hOutBoxesOpt
                    have hkO : k < sf.orig.outputs.length := by omega
                    obtain ⟨ob', hob', hget⟩ := hMapOB k sf.orig.outputs[k] (List.getElem?_eq_getElem hkO)
                    rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hob'; subst hob'
                    obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hkO)
                    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                    exact (hRb1Safe b hbMem.1 ob (hbMem.2 ▸ hget)).2.2
                  -- Helper: no input of `sf` can be an output of any func in `done ++ [fid]` (by topological order!)
                  have hInputNotDoneOrSelf : ∀ sinp ∈ sf.inputs, ∀ fid' ∈ done ++ [fid], ∀ sf',
                      sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
                      ∀ o' ∈ sf'.orig.outputs, o'.buffer ≠ sinp.orig.buffer := by
                    intro sinp hsinp fid' hfid' sf' hfsf' o' ho' heq
                    have hsf'Mem := List.mem_of_find?_eq_some hfsf'
                    have hpSf' := List.find?_some hfsf'
                    have hsf'Id : sf'.orig.id = fid' := beq_iff_eq.mp hpSf'
                    have hf'Mem := hsfr.mem_spec sf' hsf'Mem
                    have hOrigIn : sinp.orig ∈ sf.orig.inputs := (sanFunc_input_safe hsfr hsfMem hsinp).1
                    have hProd : spec.findProducer? sinp.orig.buffer = some sf'.orig :=
                      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf'Mem, o', ho', heq⟩
                    obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep sf'.orig hf'Mem sf.orig hfMem ⟨sinp.orig, hOrigIn, hProd⟩
                    rw [hsfId] at hi2; rw [hsf'Id] at hi1
                    have hi2Eq : i2 = done.length := by
                      have hget : sched.order[done.length]? = some fid := by rw [hSplit]; simp
                      have := idxOf?_eq_some_of_nodup hv.order_nodup hget
                      rw [hi2] at this; exact Option.some.inj this
                    have hi1Le : i1 ≤ done.length := by
                      rcases List.mem_append.mp hfid' with hInD | hEqF
                      · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hInD
                        have hget : sched.order[k]? = some fid' := by
                          rw [hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk]
                        have := idxOf?_eq_some_of_nodup hv.order_nodup hget
                        rw [hi1] at this; have := Option.some.inj this; omega
                      · simp only [List.mem_singleton] at hEqF; subst hEqF
                        rw [hi2] at hi1; have := Option.some.inj hi1; omega
                    omega
                  -- Helper: single `unionBoxAssoc` preserves safety, boundedness, and `BoxEvalSub`!
                  have hUnionPres : ∀ (rqA : List (Var × BoxExpr)) (inBuf : BufferExpr) (addBox : BoxExpr),
                      inBuf ∈ spec.buffers →
                      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rqA b.sym = some box →
                        box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧
                        (b.sym ∉ spec.inputs → b.constant.isNone = true → isBoundedBox box = true)) →
                      addBox.length = inBuf.dims.length →
                      BoxSafe (OkVarAtScope spec sched san 0) addBox →
                      (inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true → isBoundedBox addBox = true) →
                      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) b.sym = some box →
                        box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧
                        (b.sym ∉ spec.inputs → b.constant.isNone = true → isBoundedBox box = true)) ∧
                      (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.constant.isNone = true →
                        ∀ prevBox, getBoxAssoc rqA b.sym = some prevBox →
                          ∃ newBox, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) b.sym = some newBox ∧
                            ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox) ∧
                      (inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
                        ∃ newBox, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) inBuf.sym = some newBox ∧
                          ∀ fnEnv env, BoxEvalSub fnEnv env addBox newBox) := by
                    intro rqA inBuf addBox hInBufMem hRqSafe hAddLen hAddSafe hAddBnd
                    refine ⟨?_, ?_, ?_⟩
                    · intro b hb bx hget
                      by_cases hbs : b.sym = inBuf.sym
                      · have hbEq : b = inBuf := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                          ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, hbs.symm⟩))
                        subst hbEq
                        rw [getBoxAssoc_union_self] at hget
                        cases hprev : getBoxAssoc rqA b.sym with
                        | none => simp only [hprev, Option.some.injEq] at hget; subst hget; exact ⟨hAddLen, hAddSafe, hAddBnd⟩
                        | some prev =>
                          simp only [hprev, Option.some.injEq] at hget; subst hget
                          obtain ⟨hPLen, hPSafe, hPBnd⟩ := hRqSafe b hb prev hprev
                          exact ⟨by rw [boxUnion_length, hPLen, hAddLen, Nat.max_self],
                            boxUnion_safe hPSafe hAddSafe,
                            fun hni hnc => isBoundedBox_boxUnion (hPBnd hni hnc) (hAddBnd hni hnc)⟩
                      · rw [getBoxAssoc_union_ne _ _ hbs] at hget; exact hRqSafe b hb bx hget
                    · intro b hb hni hnc prevBox hprev
                      by_cases hbs : b.sym = inBuf.sym
                      · have hbEq : b = inBuf := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                          ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, hbs.symm⟩))
                        subst hbEq
                        obtain ⟨hPLen, hPSafe, hPBnd⟩ := hRqSafe b hb prevBox hprev
                        refine ⟨boxUnion prevBox addBox, by rw [getBoxAssoc_union_self, hprev], fun fnEnv env eU hU => ?_⟩
                        obtain ⟨va, _, hva, _, hLeft, _⟩ := evalPureBox_boxUnion_inv (hPLen.trans hAddLen.symm)
                          (hPBnd hni hnc) (hAddBnd hni hnc) (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hU
                        exact ⟨va, hva, hLeft⟩
                      · exact ⟨prevBox, by rw [getBoxAssoc_union_ne _ _ hbs]; exact hprev,
                          fun fnEnv env => boxEvalSub_refl fnEnv env prevBox⟩
                    · intro hni hnc
                      rw [getBoxAssoc_union_self]
                      cases hprev : getBoxAssoc rqA inBuf.sym with
                      | none => exact ⟨addBox, rfl, fun fnEnv env => boxEvalSub_refl fnEnv env addBox⟩
                      | some prev =>
                        obtain ⟨hPLen, hPSafe, hPBnd⟩ := hRqSafe inBuf hInBufMem prev hprev
                        refine ⟨boxUnion prev addBox, rfl, fun fnEnv env eU hU => ?_⟩
                        obtain ⟨_, vb, _, hvb, _, hRight⟩ := evalPureBox_boxUnion_inv (hPLen.trans hAddLen.symm)
                          (hPBnd hni hnc) (hAddBnd hni hnc) (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hU
                        exact ⟨vb, hvb, hRight⟩
                  -- Certify `hInFold`
                  let PIn (doneI : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
                    (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq b.sym = some box →
                      box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧
                      (b.sym ∉ spec.inputs → b.constant.isNone = true → isBoundedBox box = true)) ∧
                    (∀ v, (∀ sinp ∈ doneI, sinp.orig.buffer ≠ v) → getBoxAssoc rq v = getBoxAssoc rq0 v) ∧
                    (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.constant.isNone = true →
                      ∀ prevBox, getBoxAssoc rq0 b.sym = some prevBox →
                        ∃ newBox, getBoxAssoc rq b.sym = some newBox ∧
                          ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox) ∧
                    (∀ sinp ∈ doneI, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
                      let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
                      (inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
                        rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
                        ∃ rqBox, getBoxAssoc rq inBuf.sym = some rqBox ∧
                          ∀ fnEnv env, BoxEvalSub fnEnv env rawIn rqBox) ∧
                      (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
                        o.buffer ∈ spec.outputs →
                        rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true))
                  have hRq1Inv : PIn sf.inputs rq1 := by
                    refine foldlM_except_inv (P := PIn) sf.inputs rq0 rq1 ?_ ?_ hInFold
                    · exact ⟨hRq0, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩, by simp⟩
                    · intro doneI sinp remI rqA rqB hSplitI ⟨hSafeA, hPresA, hMonoA, hDoneIA⟩ hStepI
                      have hsinpMem : sinp ∈ sf.inputs := by rw [hSplitI]; simp
                      cases hfb : spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hStepI | some inBuf =>
                      simp only [hfb] at hStepI
                      have hInBufMem : inBuf ∈ spec.buffers ∧ inBuf.sym = sinp.orig.buffer :=
                        (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                      set rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
                      have hRawSafe : BoxSafe (OkVarAtScope spec sched san 0) rawIn :=
                        computeInputBounds_safe_at_scope hv hsfr hRootLt hsfMem hsinpMem hOutBoxesSafe
                      by_cases hInt : (!(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone) = true
                      · simp only [hInt, ↓reduceIte] at hStepI
                        have hni : inBuf.sym ∉ spec.inputs := by
                          simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hInt; exact hInt.1
                        have hnc : inBuf.constant.isNone = true := (Bool.and_eq_true .. |>.mp hInt).2
                        by_cases hBad : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true
                        · simp [hBad] at hStepI
                        · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepI; subst hStepI
                          have hRawLen : rawIn.length = inBuf.dims.length := by
                            cases h0 : (rawIn.length != inBuf.dims.length) with
                            | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
                          have hRawBnd : isBoundedBox rawIn = true := by
                            cases h0 : isBoundedBox rawIn with | true => rfl | false => simp [h0] at hBad
                          obtain ⟨hSafeB, hMonoStep, hNewRaw⟩ :=
                            hUnionPres rqA inBuf rawIn hInBufMem.1 hSafeA hRawLen hRawSafe (fun _ _ => hRawBnd)
                          refine ⟨hSafeB, ?_, ?_, ?_⟩
                          · intro v hv'
                            have hne : v ≠ inBuf.sym := hInBufMem.2 ▸ Ne.symm (hv' sinp (List.mem_append_right _ List.mem_cons_self))
                            rw [getBoxAssoc_union_ne _ _ hne]
                            exact hPresA v (fun x hx => hv' x (List.mem_append_left _ hx))
                          · intro b hb hniB hncB pb hpb
                            obtain ⟨midBox, hmid, hSub1⟩ := hMonoA b hb hniB hncB pb hpb
                            obtain ⟨newBox, hnew, hSub2⟩ := hMonoStep b hb hniB hncB midBox hmid
                            exact ⟨newBox, hnew, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                          · intro x hx inB hinB
                            rcases List.mem_append.mp hx with hxd | hx1
                            · obtain ⟨h1, h2⟩ := hDoneIA x hxd inB hinB
                              refine ⟨fun hniX hncX => ?_, h2⟩
                              obtain ⟨hl, hb, midBox, hmid, hSub1⟩ := h1 hniX hncX
                              have hinBMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinB
                              obtain ⟨newBox, hnew, hSub2⟩ := hMonoStep inB hinBMem.1 hniX hncX midBox hmid
                              exact ⟨hl, hb, newBox, hnew, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                            · simp only [List.mem_singleton] at hx1; subst hx1
                              rw [hfb] at hinB; simp only [Option.some.injEq] at hinB; subst hinB
                              obtain ⟨newBox, hnew, hSub⟩ := hNewRaw hni hnc
                              exact ⟨fun _ _ => ⟨hRawLen, hRawBnd, newBox, hnew, hSub⟩,
                                fun _ _ _ _ _ => ⟨hRawLen, hRawBnd⟩⟩
                      · simp only [hInt, Bool.false_eq_true, ↓reduceIte] at hStepI
                        have hNotInt : ¬ (inBuf.sym ∉ spec.inputs ∧ inBuf.constant.isNone = true) := by
                          rintro ⟨hni, hnc⟩; simp [hni, hnc] at hInt
                        set paddedIn := padBoxEmpty inBuf.dims.length rawIn
                        have hPadLen : paddedIn.length = inBuf.dims.length := padBoxEmpty_length _ _
                        have hPadSafe : BoxSafe (OkVarAtScope spec sched san 0) paddedIn := boxSafe_padBoxEmpty hRawSafe
                        split_ifs at hStepI with hBad
                        · simp only [Except.ok.injEq] at hStepI; subst hStepI
                          obtain ⟨hSafeB, hMonoStep, _⟩ :=
                            hUnionPres rqA inBuf paddedIn hInBufMem.1 hSafeA hPadLen hPadSafe
                              (fun hni hnc => absurd ⟨hni, hnc⟩ hNotInt)
                          refine ⟨hSafeB, ?_, ?_, ?_⟩
                          · intro v hv'
                            have hne : v ≠ inBuf.sym := hInBufMem.2 ▸ Ne.symm (hv' sinp (List.mem_append_right _ List.mem_cons_self))
                            rw [getBoxAssoc_union_ne _ _ hne]
                            exact hPresA v (fun x hx => hv' x (List.mem_append_left _ hx))
                          · intro b hb hniB hncB pb hpb
                            obtain ⟨midBox, hmid, hSub1⟩ := hMonoA b hb hniB hncB pb hpb
                            obtain ⟨newBox, hnew, hSub2⟩ := hMonoStep b hb hniB hncB midBox hmid
                            exact ⟨newBox, hnew, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                          · intro x hx inB hinB
                            rcases List.mem_append.mp hx with hxd | hx1
                            · obtain ⟨h1, h2⟩ := hDoneIA x hxd inB hinB
                              refine ⟨fun hniX hncX => ?_, h2⟩
                              obtain ⟨hl, hb, midBox, hmid, hSub1⟩ := h1 hniX hncX
                              have hinBMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinB
                              obtain ⟨newBox, hnew, hSub2⟩ := hMonoStep inB hinBMem.1 hniX hncX midBox hmid
                              exact ⟨hl, hb, newBox, hnew, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                            · simp only [List.mem_singleton] at hx1; subst hx1
                              rw [hfb] at hinB; simp only [Option.some.injEq] at hinB; subst hinB
                              refine ⟨fun hni hnc => absurd ⟨hni, hnc⟩ hNotInt, fun copyOp o hk ho hoExt => ?_⟩
                              have hNotBad2 : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = false := by
                                cases h0 : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) with
                                | false => rfl
                                | true => simp [hk, ho, hoExt, h0] at hBad
                              have hRawLen : rawIn.length = inBuf.dims.length := by
                                cases h0 : (rawIn.length != inBuf.dims.length) with
                                | true => simp [h0] at hNotBad2 | false => exact bne_eq_false_iff_eq.mp h0
                              have hRawBnd : isBoundedBox rawIn = true := by
                                cases h0 : isBoundedBox rawIn with | true => rfl | false => simp [h0] at hNotBad2
                              exact ⟨hRawLen, hRawBnd⟩
                  obtain ⟨hRq1Safe, hRq1Pres, hRq1Mono, hRq1Done⟩ := hRq1Inv
                  -- Certify the padded-copy step in `hStep` (lifts `(rb1, rq1)` to `(rb2, rq2)`)
                  have hPadLift :
                      rb2 = rb1 ∧
                      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq2 b.sym = some box →
                        box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧
                        (b.sym ∉ spec.inputs → b.constant.isNone = true → isBoundedBox box = true)) ∧
                      (∀ v, (∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v) → getBoxAssoc rq2 v = getBoxAssoc rq1 v) ∧
                      (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.constant.isNone = true →
                        ∀ prevBox, getBoxAssoc rq1 b.sym = some prevBox →
                          ∃ newBox, getBoxAssoc rq2 b.sym = some newBox ∧
                            ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox) ∧
                      (∀ copyOp o ob padInp padBuf,
                        sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
                        sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf →
                        padBuf.sym ∉ spec.inputs → padBuf.constant.isNone = true →
                        ∃ rqPad, getBoxAssoc rq2 padBuf.sym = some rqPad ∧
                          ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rqPad) := by
                    cases hk : sf.orig.kind with
                    | call _ _ _ =>
                      simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                      exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                        fun _ _ _ _ _ hck => by simp at hck⟩
                    | copy copyOp isPadded =>
                      cases isPadded with
                      | false =>
                        simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                        exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                          fun _ _ _ _ _ hck => by simp at hck⟩
                      | true =>
                        cases hsi : sf.inputs with
                        | nil =>
                          simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                          exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                            fun _ _ _ _ _ _ _ _ hget => by simp at hget⟩
                        | cons s0 r0 =>
                          cases r0 with
                          | nil =>
                            simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                            exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                              fun _ _ _ _ _ _ _ _ hget => by simp at hget⟩
                          | cons padInp r1 =>
                            cases r1 with
                            | cons _ _ =>
                              simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                              exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                fun _ _ _ _ _ _ _ _ _ _ _ _ => by
                                  have ⟨_, _, hPadS, _⟩ := hv.copy_struct sf.orig hfMem copyOp true hk
                                  obtain ⟨_, _, _, _, _, hInLen, _⟩ := hPadS rfl
                                  have hlen := hsfr.inputs_len sf hsfMem
                                  rw [hsi, hInLen] at hlen; simp at hlen⟩
                            | nil =>
                              cases hobL : outBoxes with
                              | nil =>
                                simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                  fun _ _ _ _ _ _ _ h => by simp at h⟩
                              | cons ob rOB =>
                                cases rOB with
                                | cons _ _ =>
                                  simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                  exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                    fun _ _ _ _ _ _ _ h => by simp at h⟩
                                | nil =>
                                  simp only [hk, hsi, hobL] at hStep
                                  cases hfbP : spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hStep | some padBuf =>
                                  simp only [hfbP] at hStep
                                  set padDemand := ob.take padBuf.dims.length
                                  by_cases hBadP : (padDemand.length != padBuf.dims.length || !isBoundedBox padDemand) = true
                                  · simp [hBadP] at hStep
                                  · simp only [hBadP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStep
                                    rcases hStep with ⟨rfl, rfl⟩
                                    have hPadBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                                    have hPadLen : padDemand.length = padBuf.dims.length := by
                                      cases h0 : (padDemand.length != padBuf.dims.length) with
                                      | true => simp [h0] at hBadP | false => exact bne_eq_false_iff_eq.mp h0
                                    have hPadBnd : isBoundedBox padDemand = true := by
                                      cases h0 : isBoundedBox padDemand with | true => rfl | false => simp [h0] at hBadP
                                    have hPadSafe : BoxSafe (OkVarAtScope spec sched san 0) padDemand :=
                                      boxSafe_take (hOutBoxesSafe ob (by rw [hobL]; exact List.mem_cons_self)) _
                                    obtain ⟨hSafe2, hMono2, hNew2⟩ :=
                                      hUnionPres rq1 padBuf padDemand hPadBufMem.1 hRq1Safe hPadLen hPadSafe (fun _ _ => hPadBnd)
                                    refine ⟨rfl, hSafe2, ?_, hMono2, ?_⟩
                                    · intro v hv'
                                      have hne : v ≠ padBuf.sym := by
                                        rw [hPadBufMem.2]; exact Ne.symm (hv' padInp (by simp))
                                      exact getBoxAssoc_union_ne _ _ hne
                                    · intro _ _ ob' padInp' padBuf' _ _ hob' hgetP hfbP' hniP hncP
                                      simp only [List.cons.injEq, and_true] at hob'; subst hob'
                                      simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP
                                      subst hgetP; rw [hfbP] at hfbP'; simp only [Option.some.injEq] at hfbP'; subst hfbP'
                                      exact hNew2 hniP hncP
                  obtain ⟨rfl, hPadSafe, hPadPres, hPadMono, hPadNew⟩ := hPadLift
                  -- Assemble `PRoot (done ++ [fid]) (rb2, rq2)`!
                  refine ⟨hRb1PresExt, hRb1PresConst, hRb1Safe, hPadSafe, ?_, ?_, ?_, ?_⟩
                  · intro fid' hfid' sf' hfsf'
                    rcases List.mem_append.mp hfid' with hInDone | hEqFid
                    · obtain ⟨hOutsD, hCovD⟩ := hDoneCov0 fid' hInDone sf' hfsf'
                      have hMapEq : sf'.orig.outputs.mapM (fun o => getBoxAssoc rb2 o.buffer) =
                          sf'.orig.outputs.mapM (fun o => getBoxAssoc rb0 o.buffer) :=
                        mapM_option_congr (fun o ho => hRb1PresDoneOut fid' hInDone sf' hfsf' o ho)
                      refine ⟨fun o ho => by rw [hRb1PresDoneOut fid' hInDone sf' hfsf' o ho]; exact hOutsD o ho, ?_⟩
                      intro obs hobs
                      rw [hMapEq] at hobs
                      obtain ⟨hInD, hPadD⟩ := hCovD obs hobs
                      refine ⟨fun sinp hsinp inBuf hinBuf => ?_, fun copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP => ?_⟩
                      · obtain ⟨hIntD, hExtD⟩ := hInD sinp hsinp inBuf hinBuf
                        refine ⟨fun hni hnc => ?_, hExtD⟩
                        obtain ⟨hl, hb, rq0B, hrq0B, hSub0⟩ := hIntD hni hnc
                        have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinBuf
                        obtain ⟨rq1B, hrq1B, hSub1⟩ := hRq1Mono inBuf hInMem.1 hni hnc rq0B hrq0B
                        obtain ⟨rq2B, hrq2B, hSub2⟩ := hPadMono inBuf hInMem.1 hni hnc rq1B hrq1B
                        exact ⟨hl, hb, rq2B, hrq2B, fun fnEnv env =>
                          boxEvalSub_trans (hSub0 fnEnv env) (boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env))⟩
                      · obtain ⟨rq0P, hrq0P, hSub0⟩ := hPadD copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP
                        have hPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                        obtain ⟨rq1P, hrq1P, hSub1⟩ := hRq1Mono padBuf hPMem.1 hniP hncP rq0P hrq0P
                        obtain ⟨rq2P, hrq2P, hSub2⟩ := hPadMono padBuf hPMem.1 hniP hncP rq1P hrq1P
                        exact ⟨rq2P, hrq2P, fun fnEnv env =>
                          boxEvalSub_trans (hSub0 fnEnv env) (boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env))⟩
                    · simp only [List.mem_singleton] at hEqFid; subst hEqFid
                      rw [hFindSf] at hfsf'; simp only [Option.some.injEq] at hfsf'; subst hfsf'
                      refine ⟨fun o ho => by
                          obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem ho
                          obtain ⟨_, hMap⟩ := mapM_option_getElem hOutBoxesOpt
                          obtain ⟨ob, _, hget⟩ := hMap k o (by rw [List.getElem?_eq_getElem hk, hgk])
                          exact ⟨ob, hget⟩, ?_⟩
                      intro obs hobs
                      rw [hOutBoxesOpt] at hobs; simp only [Option.some.injEq] at hobs; subst hobs
                      refine ⟨fun sinp hsinp inBuf hinBuf => ?_, hPadNew⟩
                      obtain ⟨hInt1, hExt1⟩ := hRq1Done sinp hsinp inBuf hinBuf
                      refine ⟨fun hni hnc => ?_, hExt1⟩
                      obtain ⟨hl, hb, rq1B, hrq1B, hSub1⟩ := hInt1 hni hnc
                      have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinBuf
                      obtain ⟨rq2B, hrq2B, hSub2⟩ := hPadMono inBuf hInMem.1 hni hnc rq1B hrq1B
                      exact ⟨hl, hb, rq2B, hrq2B, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                  · intro fid' hfid' sf' hfsf' o' ho' ho'NotExt b' hfb'
                    have hPresRq : getBoxAssoc rq2 o'.buffer = getBoxAssoc rq0 o'.buffer := by
                      have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ o'.buffer :=
                        fun sinp hsinp heq => hInputNotDoneOrSelf sinp hsinp fid' hfid' sf' hfsf' o' ho' heq.symm
                      rw [hPadPres o'.buffer hNoIn, hRq1Pres o'.buffer hNoIn]
                    rw [hPresRq]
                    rcases List.mem_append.mp hfid' with hInDone | hEqFid
                    · rw [hRb1PresDoneOut fid' hInDone sf' hfsf' o' ho']
                      exact hDoneEq0 fid' hInDone sf' hfsf' o' ho' ho'NotExt b' hfb'
                    · simp only [List.mem_singleton] at hEqFid; subst hEqFid
                      rw [hFindSf] at hfsf'; simp only [Option.some.injEq] at hfsf'; subst hfsf'
                      obtain ⟨bExpr, hfbE, hgetRb1⟩ := hRb1Done o' ho' ho'NotExt
                      rw [hfb', Option.some.injEq] at hfbE; subst hfbE
                      exact hgetRb1
                  · intro v hvUncon
                    have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v :=
                      fun sinp hsinp => hvUncon sf.orig hfMem sinp.orig (sanFunc_input_safe hsfr hsfMem hsinp).1
                    rw [hPadPres v hNoIn, hRq1Pres v hNoIn]
                    exact hUncon0 v hvUncon
                  · intro b hb hno hnc hfp
                    rw [hRb1Pres b.sym (fun o ho => Or.inr fun heq => by
                      have hp := findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hfMem ho
                      rw [heq, hfp] at hp; simp at hp)]
                    exact hUnprod0 b hb hno hnc hfp
      · exact hFold
    -- 3. Certify `finalizeRootBounds` (`(rBounds, rReqBounds) = finalizeRootBounds spec rBounds1 rReq1`)
    obtain ⟨hFExt, hFConst, hFRb, hFRq, hFCov, hFEq, hFUncon, hFUnprod⟩ := hFoldInv
    let PFin (done : List BufferExpr) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop :=
      (∀ v box, (v, box) ∈ extOutBoxes → getBoxAssoc st.1 v = some box) ∧
      (∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb →
        getBoxAssoc st.1 b.sym = some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩)) ∧
      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.1 b.sym = some box →
        box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧
        (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.2 b.sym = some box →
        box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) box ∧
        (b.sym ∉ spec.inputs → b.constant.isNone = true → isBoundedBox box = true)) ∧
      (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → ∀ box, getBoxAssoc rBounds1 b.sym = some box →
        getBoxAssoc st.1 b.sym = some box) ∧
      (∀ b ∈ done, ∃ box, getBoxAssoc st.1 b.sym = some box) ∧
      (∀ b ∈ done, (b.sym ∈ spec.inputs ∨ b.constant.isSome = true) →
        ∃ reqBox, getBoxAssoc st.2 b.sym = some reqBox ∧ (b.sym ∈ spec.inputs → getBoxAssoc st.1 b.sym = some reqBox))
    have hFinInv : PFin spec.buffers (rBounds, rReqBounds) := by
      rw [← hRun]; unfold finalizeRootBounds
      apply foldl_inv (P := PFin) spec.buffers (rBounds1, rReq1)
      · exact ⟨hFExt, hFConst, fun b hb bx hg =>
          let ⟨a, c, d⟩ := hFRb b hb bx hg; ⟨a, c, fun _ => d⟩,
          hFRq, fun _ _ _ _ hg => hg, by simp, by simp⟩
      · intro done b rem ⟨rbA, rqA⟩ hSplit ⟨h1, h2, h3, h4, h5, h6, h7⟩
        have hbMem : b ∈ spec.buffers := by rw [hSplit]; simp
        have hbNotInDone : ∀ x ∈ done, x.sym ≠ b.sym := by
          intro x hx heq
          have hnd := hv.buf_syms_nodup
          rw [hSplit, List.map_append, List.map_cons, List.nodup_append] at hnd
          exact hnd.2.2 b.sym (List.mem_map.mpr ⟨x, hx, heq⟩) b.sym List.mem_cons_self rfl
        by_cases hIn : b.sym ∈ spec.inputs
        · simp only [hIn, ↓reduceIte]
          set reqB := (getBoxAssoc rqA b.sym).getD (List.replicate b.dims.length emptyIntervalExpr)
          have hReqProps : reqB.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) reqB := by
            cases hq : getBoxAssoc rqA b.sym with
            | none => simp [reqB, hq]; exact boxSafe_replicate_empty _
            | some bx => simp only [reqB, hq, Option.getD_some]; exact ⟨(h4 b hbMem bx hq).1, (h4 b hbMem bx hq).2.1⟩
          have hbNotOut : b.sym ∉ spec.outputs := by
            intro hOut
            obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hIn
            obtain ⟨_, _, _, f, hf, o, ho, hob⟩ := hv.outputs_valid b.sym hOut
            exact hNoP f hf o ho hob
          have hbNotConst : b.constant.isNone = true := by
            obtain ⟨b', hfb', hnc', _⟩ := hv.inputs_valid b.sym hIn
            have hbEq : b' = b := Option.some.inj (hfb'.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, rfl⟩))
            exact hbEq ▸ hnc'
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro v bx hvm
            have hvOut : v ∈ spec.outputs := by rw [← hExtOutMap]; exact List.mem_map.mpr ⟨(v, bx), hvm, rfl⟩
            have hne : v ≠ b.sym := fun heq => hbNotOut (heq ▸ hvOut)
            rw [getBoxAssoc_set_ne _ _ hne]; exact h1 v bx hvm
          · intro x hx cb hxcb
            have hne : x.sym ≠ b.sym := fun heq => by
              have hxEq : x = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hx, rfl⟩).symm.trans
                ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, heq.symm⟩))
              subst hxEq; simp [hxcb] at hbNotConst
            rw [getBoxAssoc_set_ne _ _ hne]; exact h2 x hx cb hxcb
          · intro x hx bx hg
            by_cases hxs : x.sym = b.sym
            · rw [hxs, getBoxAssoc_set_self] at hg; simp at hg; subst hg
              have hxEq : x = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hx, rfl⟩).symm.trans
                ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hxs.symm⟩))
              subst hxEq; exact ⟨hReqProps.1, hReqProps.2, fun hni => absurd hIn hni⟩
            · rw [getBoxAssoc_set_ne _ _ hxs] at hg; exact h3 x hx bx hg
          · intro x hx bx hg
            by_cases hxs : x.sym = b.sym
            · rw [hxs, getBoxAssoc_set_self] at hg; simp at hg; subst hg
              have hxEq : x = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hx, rfl⟩).symm.trans
                ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hxs.symm⟩))
              subst hxEq; exact ⟨hReqProps.1, hReqProps.2, fun hni _ => absurd hIn hni⟩
            · rw [getBoxAssoc_set_ne _ _ hxs] at hg; exact h4 x hx bx hg
          · intro x hx hni bx hg
            have hne : x.sym ≠ b.sym := fun heq => hni (heq ▸ hIn)
            rw [getBoxAssoc_set_ne _ _ hne]; exact h5 x hx hni bx hg
          · intro x hx
            rcases List.mem_append.mp hx with hxd | hx1
            · rw [getBoxAssoc_set_ne _ _ (hbNotInDone x hxd)]; exact h6 x hxd
            · simp only [List.mem_singleton] at hx1; subst hx1; exact ⟨reqB, getBoxAssoc_set_self _ _ _⟩
          · intro x hx hor
            rcases List.mem_append.mp hx with hxd | hx1
            · rw [getBoxAssoc_set_ne _ _ (hbNotInDone x hxd), getBoxAssoc_set_ne _ _ (hbNotInDone x hxd)]
              exact h7 x hxd hor
            · simp only [List.mem_singleton] at hx1; subst hx1
              exact ⟨reqB, getBoxAssoc_set_self _ _ _, fun _ => getBoxAssoc_set_self _ _ _⟩
        · simp only [hIn, ↓reduceIte]
          by_cases hConst : b.constant.isSome = true
          · simp only [hConst, ↓reduceIte]
            set reqB := (getBoxAssoc rqA b.sym).getD (List.replicate b.dims.length emptyIntervalExpr)
            have hReqProps : reqB.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san 0) reqB := by
              cases hq : getBoxAssoc rqA b.sym with
              | none => simp [reqB, hq]; exact boxSafe_replicate_empty _
              | some bx => simp only [reqB, hq, Option.getD_some]; exact ⟨(h4 b hbMem bx hq).1, (h4 b hbMem bx hq).2.1⟩
            refine ⟨h1, h2, h3, ?_, h5, ?_, ?_⟩
            · intro x hx bx hg
              by_cases hxs : x.sym = b.sym
              · rw [hxs, getBoxAssoc_set_self] at hg; simp at hg; subst hg
                have hxEq : x = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hx, rfl⟩).symm.trans
                  ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hxs.symm⟩))
                subst hxEq; exact ⟨hReqProps.1, hReqProps.2, fun _ hnc => by cases hc0 : x.constant <;> simp [hc0] at hnc hConst⟩
              · rw [getBoxAssoc_set_ne _ _ hxs] at hg; exact h4 x hx bx hg
            · intro x hx
              rcases List.mem_append.mp hx with hxd | hx1
              · exact h6 x hxd
              · simp only [List.mem_singleton] at hx1; subst hx1
                obtain ⟨cb, hcb⟩ := Option.isSome_iff_exists.mp hConst
                exact ⟨_, h2 x hbMem cb hcb⟩
            · intro x hx hor
              rcases List.mem_append.mp hx with hxd | hx1
              · rw [getBoxAssoc_set_ne _ _ (hbNotInDone x hxd)]; exact h7 x hxd hor
              · simp only [List.mem_singleton] at hx1; subst hx1
                exact ⟨reqB, getBoxAssoc_set_self _ _ _, fun hi => absurd hi hIn⟩
          · simp only [hConst, Bool.false_eq_true, ↓reduceIte]
            cases hGetB : getBoxAssoc rbA b.sym with
            | some existing =>
              refine ⟨h1, h2, h3, h4, h5, ?_, ?_⟩
              · intro x hx
                rcases List.mem_append.mp hx with hxd | hx1
                · exact h6 x hxd
                · simp only [List.mem_singleton] at hx1; subst hx1; exact ⟨existing, hGetB⟩
              · intro x hx hor
                rcases List.mem_append.mp hx with hxd | hx1
                · exact h7 x hxd hor
                · simp only [List.mem_singleton] at hx1; subst hx1
                  rcases hor with hi | hc
                  · exact absurd hi hIn
                  · exact absurd hc hConst
            | none =>
              have hbNotInRb1 : getBoxAssoc rBounds1 b.sym = none := by
                cases h0 : getBoxAssoc rBounds1 b.sym with
                | none => rfl
                | some bx => have := h5 b hbMem hIn bx h0; rw [hGetB] at this; simp at this
              refine ⟨?_, ?_, ?_, h4, ?_, ?_, ?_⟩
              · intro v bx hvm
                have hne : v ≠ b.sym := fun heq => by
                  have := hFExt v bx hvm; rw [heq, hbNotInRb1] at this; simp at this
                rw [getBoxAssoc_set_ne _ _ hne]; exact h1 v bx hvm
              · intro x hx cb hxcb
                have hne : x.sym ≠ b.sym := fun heq => by
                  have := hFConst x hx cb hxcb; rw [heq, hbNotInRb1] at this; simp at this
                rw [getBoxAssoc_set_ne _ _ hne]; exact h2 x hx cb hxcb
              · intro x hx bx hg
                by_cases hxs : x.sym = b.sym
                · rw [hxs, getBoxAssoc_set_self] at hg; simp at hg; subst hg
                  have hxEq : x = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hx, rfl⟩).symm.trans
                    ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hxs.symm⟩))
                  subst hxEq
                  exact ⟨by simp, boxSafe_replicate_empty _, fun _ => isBoundedBox_emptyReplicate _⟩
                · rw [getBoxAssoc_set_ne _ _ hxs] at hg; exact h3 x hx bx hg
              · intro x hx hni bx hg
                have hne : x.sym ≠ b.sym := fun heq => by rw [heq, hbNotInRb1] at hg; simp at hg
                rw [getBoxAssoc_set_ne _ _ hne]; exact h5 x hx hni bx hg
              · intro x hx
                rcases List.mem_append.mp hx with hxd | hx1
                · rw [getBoxAssoc_set_ne _ _ (hbNotInDone x hxd)]; exact h6 x hxd
                · simp only [List.mem_singleton] at hx1; subst hx1
                  exact ⟨_, getBoxAssoc_set_self _ _ _⟩
              · intro x hx hor
                rcases List.mem_append.mp hx with hxd | hx1
                · obtain ⟨rqB, hrqB, hInB⟩ := h7 x hxd hor
                  exact ⟨rqB, hrqB, fun hxi => by rw [getBoxAssoc_set_ne _ _ (hbNotInDone x hxd)]; exact hInB hxi⟩
                · simp only [List.mem_singleton] at hx1; subst hx1
                  rcases hor with hi | hc
                  · exact absurd hi hIn
                  · exact absurd hc hConst
    -- 4. Extract all 6 conclusions from `hFinInv` + `hFoldInv`!
    obtain ⟨hOutF, hConstF, hRbSafeF, hRqSafeF, hPresNonInF, hRbDenseF, hRqDenseF⟩ := hFinInv
    refine ⟨hOutF, hConstF, ?_, ?_, ?_, ?_⟩
    · intro b hb
      obtain ⟨box, hbox⟩ := hRbDenseF b hb
      obtain ⟨hl, hs, hbd⟩ := hRbSafeF b hb box hbox
      exact ⟨box, hbox, hl, hs, hbd⟩
    · intro b hb hor
      obtain ⟨rqBox, hrqBox, hInEq⟩ := hRqDenseF b hb hor
      obtain ⟨hl, hs, _⟩ := hRqSafeF b hb rqBox hrqBox
      exact ⟨rqBox, hrqBox, hl, hs, hInEq⟩
    · intro b hb hni hno hnc hUncon
      cases hfp : spec.findProducer? b.sym with
      | some f =>
        obtain ⟨hfMem, o, ho, hobEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hfp
        obtain ⟨sf, hsfFind, hsfOrig⟩ := hsfr.complete f hfMem
        have hfb : spec.findBuffer? o.buffer = some b := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hobEq.symm⟩
        have h1 := hFEq f.id (hv.order_mem f hfMem) sf hsfFind o (hsfOrig ▸ ho) (hobEq ▸ hno) b hfb
        rw [hobEq, hFUncon b.sym hUncon, Option.getD_none] at h1
        exact hPresNonInF b hb hni _ h1
      | none =>
        -- Unproduced internal buffer: `rBounds1` had `none`, so `finalizeRootBounds` filled `List.replicate _ emptyIntervalExpr`.
        have hNotInRb1 : getBoxAssoc rBounds1 b.sym = none := hFUnprod b hb hno hnc hfp
        -- Now trace `finalizeRootBounds` on `b` (which is not input, not constant, and `rBounds1` is `none`)!
        have hFinUnprod : ∀ (xs : List BufferExpr) (s0 : List (Var × BoxExpr) × List (Var × BoxExpr)),
            (xs.map (·.sym)).Nodup → b ∈ xs → getBoxAssoc s0.1 b.sym = none →
            getBoxAssoc (xs.foldl (fun (rb, rq) b' =>
              if b'.sym ∈ spec.inputs then
                let reqB := (getBoxAssoc rq b'.sym).getD (List.replicate b'.dims.length emptyIntervalExpr)
                (setBoxAssoc rb b'.sym reqB, setBoxAssoc rq b'.sym reqB)
              else if b'.constant.isSome then
                let reqB := (getBoxAssoc rq b'.sym).getD (List.replicate b'.dims.length emptyIntervalExpr)
                (rb, setBoxAssoc rq b'.sym reqB)
              else
                match getBoxAssoc rb b'.sym with
                | some _ => (rb, rq)
                | none => (setBoxAssoc rb b'.sym (List.replicate b'.dims.length emptyIntervalExpr), rq)) s0).1 b.sym =
              some (List.replicate b.dims.length emptyIntervalExpr) := by
          intro xs
          induction xs with
          | nil => intro _ _ h; simp at h
          | cons x rest ih =>
            intro s0 hnd hmem hNone
            simp only [List.map_cons, List.nodup_cons] at hnd
            simp only [List.foldl_cons]
            rcases List.mem_cons.mp hmem with rfl | hmr
            · have hCFalse : b.constant.isSome = false := by cases hc : b.constant <;> simp_all
              simp only [hni, hCFalse, Bool.false_eq_true, ↓reduceIte, hNone]
              have hPres : ∀ (ys : List BufferExpr) (t0 : List (Var × BoxExpr) × List (Var × BoxExpr)),
                  (∀ y ∈ ys, y.sym ≠ b.sym) →
                  getBoxAssoc t0.1 b.sym = some (List.replicate b.dims.length emptyIntervalExpr) →
                  getBoxAssoc (ys.foldl (fun (rb, rq) b' =>
                    if b'.sym ∈ spec.inputs then
                      let reqB := (getBoxAssoc rq b'.sym).getD (List.replicate b'.dims.length emptyIntervalExpr)
                      (setBoxAssoc rb b'.sym reqB, setBoxAssoc rq b'.sym reqB)
                    else if b'.constant.isSome then
                      let reqB := (getBoxAssoc rq b'.sym).getD (List.replicate b'.dims.length emptyIntervalExpr)
                      (rb, setBoxAssoc rq b'.sym reqB)
                    else
                      match getBoxAssoc rb b'.sym with
                      | some _ => (rb, rq)
                      | none => (setBoxAssoc rb b'.sym (List.replicate b'.dims.length emptyIntervalExpr), rq)) t0).1 b.sym =
                    some (List.replicate b.dims.length emptyIntervalExpr) := by
                intro ys; induction ys with
                | nil => intro t0 _ h0; exact h0
                | cons y ry ihy =>
                  intro t0 hny h0
                  simp only [List.foldl_cons]
                  apply ihy _ (fun z hz => hny z (List.mem_cons_of_mem _ hz))
                  have hne : b.sym ≠ y.sym := Ne.symm (hny y List.mem_cons_self)
                  by_cases hyI : y.sym ∈ spec.inputs
                  · simp only [hyI, ↓reduceIte]; rw [getBoxAssoc_set_ne _ _ hne]; exact h0
                  · by_cases hyC : y.constant.isSome = true
                    · simp only [hyI, hyC, ↓reduceIte]; exact h0
                    · simp only [hyI, hyC, Bool.false_eq_true, ↓reduceIte]
                      cases getBoxAssoc t0.1 y.sym with
                      | some _ => exact h0
                      | none => rw [getBoxAssoc_set_ne _ _ hne]; exact h0
              exact hPres rest _ (fun y hy heq => hnd.1 (List.mem_map.mpr ⟨y, hy, heq⟩)) (getBoxAssoc_set_self _ _ _)
            · have hne : b.sym ≠ x.sym := fun heq => hnd.1 (List.mem_map.mpr ⟨b, hmr, heq⟩)
              apply ih _ hnd.2 hmr
              by_cases hxI : x.sym ∈ spec.inputs
              · simp only [hxI, ↓reduceIte]; rw [getBoxAssoc_set_ne _ _ hne]; exact hNone
              · by_cases hxC : x.constant.isSome = true
                · simp only [hxI, hxC, ↓reduceIte]; exact hNone
                · simp only [hxI, hxC, Bool.false_eq_true, ↓reduceIte]
                  cases getBoxAssoc s0.1 x.sym with
                  | some _ => exact hNone
                  | none => rw [getBoxAssoc_set_ne _ _ hne]; exact hNone
        have hRbEq : rBounds = (finalizeRootBounds spec rBounds1 rReq1).1 := (congrArg Prod.fst hRun).symm
        rw [hRbEq]; unfold finalizeRootBounds
        exact hFinUnprod spec.buffers (rBounds1, rReq1) hv.buf_syms_nodup hb hNotInRb1
    · intro sf hsf outBoxes hOutBoxes
      have hfMem := hsfr.mem_spec sf hsf
      have hFidInOrd : sf.orig.id ∈ sched.order := hv.order_mem sf.orig hfMem
      have hFindSf := (findSanFunc?_eq_some_iff hsfr).mpr ⟨hsf, rfl⟩
      obtain ⟨hOuts1, hCov1⟩ := hFCov sf.orig.id hFidInOrd sf hFindSf
      -- Outputs of `sf` are never in `spec.inputs`, so `rBounds` agrees with `rBounds1` on `sf.orig.outputs`!
      have hOutAgree : ∀ o ∈ sf.orig.outputs, getBoxAssoc rBounds o.buffer = getBoxAssoc rBounds1 o.buffer := by
        intro o ho
        obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
        have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        have hNotIn : b.sym ∉ spec.inputs := fun hi => by
          obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi
          exact hNoP sf.orig hfMem o ho hbMem.2.symm
        obtain ⟨ob1, hob1⟩ := hOuts1 o ho
        rw [hob1, ← hbMem.2]; exact hPresNonInF b hbMem.1 hNotIn ob1 (hbMem.2 ▸ hob1)
      have hOutBoxes1 : sf.orig.outputs.mapM (fun o => getBoxAssoc rBounds1 o.buffer) = some outBoxes := by
        rw [← mapM_option_congr hOutAgree]; exact hOutBoxes
      obtain ⟨hInCov, hPadCov⟩ := hCov1 outBoxes hOutBoxes1
      refine ⟨fun sinp hsinp inBuf hinBuf => ?_, fun copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP rootPadBox hRootPad => ?_⟩
      · obtain ⟨hIntC, hExtC⟩ := hInCov sinp hsinp inBuf hinBuf
        refine ⟨fun hni hnc => ?_, hExtC⟩
        obtain ⟨hl, hb, rqBox, hrqBox, hSub⟩ := hIntC hni hnc
        refine ⟨hl, hb, fun rootInBox hRootIn fnEnv env => ?_⟩
        have hOrigIn := (sanFunc_input_safe hsfr hsf hsinp).1
        obtain ⟨inB', hfb', _, _, _, _, hProdOr⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig hOrigIn
        rw [hinBuf] at hfb'; simp at hfb'; subst hfb'
        have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinBuf
        have hHasProd : ∃ g ∈ spec.funcs, ∃ o ∈ g.outputs, o.buffer = inBuf.sym := by
          rcases hProdOr with hi | hc | hp
          · exact absurd (hInMem.2 ▸ hi) hni
          · cases hc0 : inBuf.constant <;> simp [hc0] at hnc hc
          · obtain ⟨g, hg, o, ho, hob⟩ := hp; exact ⟨g, hg, o, ho, hob.trans hInMem.2.symm⟩
        have hNotExtOut : inBuf.sym ∉ spec.outputs := hInMem.2 ▸ hv.outputs_sinks sf.orig hfMem sinp.orig hOrigIn
        obtain ⟨g, hg, og, hog, hogEq⟩ := hHasProd
        obtain ⟨sg, hsgFind, hsgOrig⟩ := hsfr.complete g hg
        have hRb1Eq := hFEq g.id (hv.order_mem g hg) sg hsgFind og (hsgOrig ▸ hog) (hogEq ▸ hNotExtOut) inBuf (hogEq.symm ▸ (hInMem.2 ▸ hinBuf))
        rw [hogEq, hrqBox, Option.getD_some] at hRb1Eq
        have hRbEq := hPresNonInF inBuf hInMem.1 hni rqBox hRb1Eq
        rw [hRootIn] at hRbEq; simp only [Option.some.injEq] at hRbEq; subst hRbEq
        exact hSub fnEnv env
      · obtain ⟨rqPad, hrqPad, hSub⟩ := hPadCov copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP
        have hPadMemS : padInp ∈ sf.inputs := List.mem_of_getElem? hgetP
        have hOrigPad := (sanFunc_input_safe hsfr hsf hPadMemS).1
        obtain ⟨pB', hfb', _, _, _, _, hProdOr⟩ := hv.funcs_inputs_valid sf.orig hfMem padInp.orig hOrigPad
        rw [hfbP] at hfb'; simp at hfb'; subst hfb'
        have hPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
        have hHasProd : ∃ g ∈ spec.funcs, ∃ og ∈ g.outputs, og.buffer = padBuf.sym := by
          rcases hProdOr with hi | hc | hp
          · exact absurd (hPMem.2 ▸ hi) hniP
          · cases hc0 : padBuf.constant <;> simp [hc0] at hncP hc
          · obtain ⟨g, hg, og, hog, hob'⟩ := hp; exact ⟨g, hg, og, hog, hob'.trans hPMem.2.symm⟩
        have hNotExtOut : padBuf.sym ∉ spec.outputs := hPMem.2 ▸ hv.outputs_sinks sf.orig hfMem padInp.orig hOrigPad
        obtain ⟨g, hg, og, hog, hogEq⟩ := hHasProd
        obtain ⟨sg, hsgFind, hsgOrig⟩ := hsfr.complete g hg
        have hRb1Eq := hFEq g.id (hv.order_mem g hg) sg hsgFind og (hsgOrig ▸ hog) (hogEq ▸ hNotExtOut) padBuf (hogEq.symm ▸ (hPMem.2 ▸ hfbP))
        rw [hogEq, hrqPad, Option.getD_some] at hRb1Eq
        have hRbEq := hPresNonInF padBuf hPMem.1 hniP rqPad hRb1Eq
        rw [hRootPad] at hRbEq; simp only [Option.some.injEq] at hRbEq; subst hRbEq
        exact hSub

/-! ### Section 2b: Scope-Agreeing Evaluation & Root Monotonicity (`computeRootBounds_mono`) -/

theorem evalPureInterval_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env} {iv : IntervalExpr}
    (hSafe : IntervalSafe (fun v => ρ₁ v = ρ₂ v) iv) :
    evalPureInterval fnEnv ρ₁ iv = evalPureInterval fnEnv ρ₂ iv := by
  unfold evalPureInterval
  cases h1 : iv.min with
  | none =>
    cases h2 : iv.max with
    | none => rfl
    | some e2 =>
      obtain ⟨_, _, hvs2⟩ := hSafe.2 e2 h2
      simp only [bind, Except.bind, evalPureInt_agreeOn fnEnv e2 hvs2]
  | some e1 =>
    obtain ⟨_, _, hvs1⟩ := hSafe.1 e1 h1
    cases h2 : iv.max with
    | none => simp only [bind, Except.bind, evalPureInt_agreeOn fnEnv e1 hvs1]
    | some e2 =>
      obtain ⟨_, _, hvs2⟩ := hSafe.2 e2 h2
      simp only [bind, Except.bind, evalPureInt_agreeOn fnEnv e1 hvs1, evalPureInt_agreeOn fnEnv e2 hvs2]

theorem boxDimSub_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env} {box : BoxExpr} {conc : Box}
    {okVar : Var → Prop}
    (hSafe : BoxSafe okVar box)
    (hAgree : ∀ v, okVar v → ρ₁ v = ρ₂ v)
    (hSub : BoxDimSub fnEnv ρ₁ box conc) :
    BoxDimSub fnEnv ρ₂ box conc := by
  refine ⟨hSub.1, fun d siv civ hsiv hciv => ?_⟩
  have hIvAgree : IntervalSafe (fun v => ρ₁ v = ρ₂ v) siv := by
    obtain ⟨h1, h2⟩ := hSafe siv (List.mem_of_getElem? hsiv)
    exact ⟨fun e he => exprSafe_mono hAgree (h1 e he), fun e he => exprSafe_mono hAgree (h2 e he)⟩
  rw [← evalPureInterval_agreeOn hIvAgree]
  exact hSub.2 d siv civ hsiv hciv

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
      | const k => rfl
      | var v =>
        dsimp only
        cases hdb : dimBounds v with
        | some iv => rfl
        | none =>
          simp only [bind, Except.bind]
          rw [evalPureInt_agreeOn fnEnv (.var v) hAgree]
      | binOp op a b =>
        simp only [isPureExpr, Bool.and_eq_true] at hp
        have ha : ∀ v, exprMentionsVar v a = true → ρ₁ v = ρ₂ v :=
          fun v hvm => hAgree v (by simp [exprMentionsVar, hvm])
        have hb : ∀ v, exprMentionsVar v b = true → ρ₁ v = ρ₂ v :=
          fun v hvm => hAgree v (by simp [exprMentionsVar, hvm])
        cases op <;> simp only [bind, Except.bind]
        all_goals first
          | (rw [evalExprBounds_agreeOn hp.1 ha, evalExprBounds_agreeOn hp.2 hb])
          | (cases b with
             | const c =>
               by_cases hc : c > 0
               · simp only [hc, ↓reduceIte, evalExprBounds_agreeOn hp.1 ha]
               · simp only [hc, ↓reduceIte]
             | _ => rfl)
      | select c t f =>
        simp only [isPureExpr, Bool.and_eq_true] at hp
        have ht : ∀ v, exprMentionsVar v t = true → ρ₁ v = ρ₂ v :=
          fun v hvm => hAgree v (by simp [exprMentionsVar, hvm])
        have hf : ∀ v, exprMentionsVar v f = true → ρ₁ v = ρ₂ v :=
          fun v hvm => hAgree v (by simp [exprMentionsVar, hvm])
        simp only [bind, Except.bind, evalExprBounds_agreeOn hp.1.2 ht, evalExprBounds_agreeOn hp.2 hf]
      | intrinsic fn args =>
        cases fn with
        | abs =>
          cases args with
          | nil => rfl
          | cons a0 rest =>
            cases a0 with
            | none => rfl
            | some a =>
              cases rest with
              | cons _ _ => rfl
              | nil =>
                simp only [isPureExpr, isPureExprOptList, Bool.and_true] at hp
                have ha : ∀ v, exprMentionsVar v a = true → ρ₁ v = ρ₂ v :=
                  fun v hvm => hAgree v (by simp [exprMentionsVar, exprMentionsVarOptList, hvm])
                simp only [bind, Except.bind, evalExprBounds_agreeOn hp ha]
        | _ => rfl
      | call _ _ => rfl
      | not _ => rfl
      | bufField _ _ => rfl
      | constBuf _ => rfl
      | letE _ _ => rfl
termination_by e => sizeOf e

theorem evalIntervalBounds_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env}
    {dimBounds : Var → Option Interval} {iv : IntervalExpr}
    (hSafe : IntervalSafe (fun v => ρ₁ v = ρ₂ v) iv) :
    evalIntervalBounds fnEnv ρ₁ dimBounds iv = evalIntervalBounds fnEnv ρ₂ dimBounds iv := by
  unfold evalIntervalBounds
  cases h1 : iv.min with
  | none =>
    cases h2 : iv.max with
    | none => rfl
    | some e2 =>
      obtain ⟨hp2, _, hvs2⟩ := hSafe.2 e2 h2
      simp only [bind, Except.bind, evalExprBounds_agreeOn hp2 hvs2]
  | some e1 =>
    obtain ⟨hp1, _, hvs1⟩ := hSafe.1 e1 h1
    cases h2 : iv.max with
    | none => simp only [bind, Except.bind, evalExprBounds_agreeOn hp1 hvs1]
    | some e2 =>
      obtain ⟨hp2, _, hvs2⟩ := hSafe.2 e2 h2
      simp only [bind, Except.bind, evalExprBounds_agreeOn hp1 hvs1, evalExprBounds_agreeOn hp2 hvs2]

theorem evalFuncInputBounds_agreeOn {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env}
    {f : Func} {inp : FuncInput} {concOutBoxes : List Box}
    (hB : BoxSafe (fun v => ρ₁ v = ρ₂ v) inp.bounds)
    (hIC : BoxSafe (fun v => ρ₁ v = ρ₂ v) inp.inputCrop) :
    evalFuncInputBounds fnEnv ρ₁ f inp concOutBoxes =
    evalFuncInputBounds fnEnv ρ₂ f inp concOutBoxes := by
  unfold evalFuncInputBounds
  have hMapM : ∀ {α γ ε : Type} {g₁ g₂ : α → Except ε γ} (xs : List α),
      (∀ a ∈ xs, g₁ a = g₂ a) → xs.mapM g₁ = xs.mapM g₂ := by
    intro α γ ε g₁ g₂ xs
    induction xs with
    | nil => intro _; rfl
    | cons x rx ih =>
      intro h
      simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure,
        h x List.mem_cons_self, ih (fun a ha => h a (List.mem_cons_of_mem _ ha))]
  apply hMapM
  intro ⟨iv, d⟩ hmem
  have hivMem : iv ∈ inp.bounds := by
    obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hmem
    have hk' : k < inp.bounds.length := by simpa using hk
    rw [List.getElem_zipIdx] at hget
    have hEq : iv = inp.bounds[k] := (Prod.mk.inj hget).1.symm
    rw [hEq]; exact List.getElem_mem hk'
  dsimp only
  rw [evalIntervalBounds_agreeOn (hB iv hivMem)]
  simp only [bind, Except.bind]
  cases evalIntervalBounds fnEnv ρ₂ (collectOutputDimBounds f inp.outputSlice concOutBoxes) iv with
  | error _ => rfl
  | ok base =>
    cases hic : inp.inputCrop[d]? with
    | none => rfl
    | some ic =>
      have hicSafe := hIC ic (List.mem_of_getElem? hic)
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [hnt, ↓reduceIte]
        cases h1 : ic.min with
        | none =>
          cases h2 : ic.max with
          | none => rfl
          | some e2 =>
            obtain ⟨_, _, hvs2⟩ := hicSafe.2 e2 h2
            simp only [evalPureInt_agreeOn fnEnv e2 hvs2]
        | some e1 =>
          obtain ⟨_, _, hvs1⟩ := hicSafe.1 e1 h1
          cases h2 : ic.max with
          | none => simp only [evalPureInt_agreeOn fnEnv e1 hvs1]
          | some e2 =>
            obtain ⟨_, _, hvs2⟩ := hicSafe.2 e2 h2
            simp only [evalPureInt_agreeOn fnEnv e1 hvs1, evalPureInt_agreeOn fnEnv e2 hvs2]
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte]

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
  have hfMem := hsfr.mem_spec sf hsf
  obtain ⟨idx, hIdx, hGetIdx⟩ := List.getElem_of_mem hsinp
  have hIdxO : idx < sf.orig.inputs.length := by rw [← hsfr.inputs_len sf hsf]; exact hIdx
  have hGetS : sf.inputs[idx]? = some sinp := by rw [List.getElem?_eq_getElem hIdx, hGetIdx]
  have hGetO : sf.orig.inputs[idx]? = some sf.orig.inputs[idx] := List.getElem?_eq_getElem hIdxO
  obtain ⟨hOrig, hLenB, hLenIC, hLenOS, hShapeOS, hICSafe, hBSafe⟩ :=
    hsfr.inputs_safe sf hsf idx sinp sf.orig.inputs[idx] hGetS hGetO
  have hOrigMem : sinp.orig ∈ sf.orig.inputs := hOrig ▸ List.getElem_mem hIdxO
  obtain ⟨concInBox, hConcRoot, hConcSub⟩ := hReq.backward_closed sf.orig hfMem sinp.orig hOrigMem
  have hConcSan : evalFuncInputBounds fnEnv sanEnv sf.toFunc sinp.toFuncInput
      (sf.orig.outputs.map fun o => reqBox o.buffer) = .ok concInBox := by
    apply evalFuncInputBounds_sanitized_eq hv hExt hInit hSound hfMem
      (hOrig ▸ hLenB) (hOrig ▸ hLenIC) (hOrig ▸ hLenOS) (hOrig ▸ hShapeOS)
    · intro d icS icO h1 h2
      exact hEv.inputCrop_eq sf hsf idx sinp sf.orig.inputs[idx] hGetS hGetO d icS icO h1 (hOrig ▸ h2)
    · intro dimBounds hSOut hDL d ivS ivO h1 h2
      exact hEv.bounds_eq sf hsf idx sinp sf.orig.inputs[idx] hGetS hGetO hSOut hDL d ivS ivO h1 (hOrig ▸ h2)
    · exact hConcRoot
  have hConcCur : evalFuncInputBounds fnEnv curEnv sf.toFunc sinp.toFuncInput
      (sf.orig.outputs.map fun o => reqBox o.buffer) = .ok concInBox := by
    rw [evalFuncInputBounds_agreeOn (ρ₂ := sanEnv)]
    · exact hConcSan
    · intro iv hiv
      obtain ⟨a, b⟩ := hBSafe iv hiv
      exact ⟨fun e he => exprSafe_mono hAgree0 (a e he), fun e he => exprSafe_mono hAgree0 (b e he)⟩
    · intro iv hiv
      obtain ⟨a, b⟩ := hICSafe iv hiv
      exact ⟨fun e he => exprSafe_mono hAgree0 (a e he), fun e he => exprSafe_mono hAgree0 (b e he)⟩
  apply computeInputBounds_mono (concOutBoxes := sf.orig.outputs.map fun o => reqBox o.buffer)
  · simp [hLenOB]
  · intro ob hob
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hob
    have hjO : j < sf.orig.outputs.length := by omega
    exact (hOBProps j sf.orig.outputs[j] ob (List.getElem?_eq_getElem hjO) (by rw [List.getElem?_eq_getElem hj, hgj])).1
  · intro j sb cb hsb hcb
    have hjO : j < sf.orig.outputs.length := by
      have := (List.getElem?_eq_some_iff.mp hcb).1; simpa using this
    simp only [List.getElem?_map, List.getElem?_eq_getElem hjO, Option.map_some, Option.some.injEq] at hcb
    subst hcb
    obtain ⟨_, hBnd, hSub⟩ := hOBProps j sf.orig.outputs[j] sb (List.getElem?_eq_getElem hjO) hsb
    exact ⟨hSub.1, boxDimSub_bounded_eval hBnd hSub⟩
  · intro iv hiv
    obtain ⟨a, b⟩ := hBSafe iv hiv
    exact ⟨fun e he => ⟨(a e he).1, (a e he).2.1⟩, fun e he => ⟨(b e he).1, (b e he).2.1⟩⟩
  · exact boxSafe_true_of_okVar hICSafe
  · exact hConcCur
  · exact hConcSub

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
  have hRootLt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  unfold computeRootBounds at hRun
  simp only [bind, Except.bind] at hRun
  cases hFold : sched.order.foldlM (rootPropagateFunc spec sanFuncs)
      (initConstRootBounds spec.buffers extOutBoxes, []) with
  | error _ => simp [hFold] at hRun
  | ok pFin =>
    rcases pFin with ⟨rBounds1, rReq1⟩
    simp only [hFold, Except.ok.injEq] at hRun
    -- Helper: `initConstRootBounds` satisfies `BoxDimSub` on all non-constant buffers (which are extOutBoxes!).
    have hInitMono : ∀ b ∈ spec.buffers, b.constant.isNone = true →
        ∀ box, getBoxAssoc (initConstRootBounds spec.buffers extOutBoxes) b.sym = some box →
          BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true ∧
          BoxDimSub fnEnv sanEnv box (reqBox b.sym) := by
      let PI (done : List BufferExpr) (acc : List (Var × BoxExpr)) : Prop :=
        ∀ b ∈ spec.buffers, b.constant.isNone = true →
          ∀ box, getBoxAssoc acc b.sym = some box →
            BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true ∧
            BoxDimSub fnEnv sanEnv box (reqBox b.sym)
      suffices hPI : PI spec.buffers (initConstRootBounds spec.buffers extOutBoxes) from hPI
      unfold initConstRootBounds
      apply foldl_inv (P := PI) spec.buffers extOutBoxes
      · intro b hb hnc box hget
        unfold getBoxAssoc at hget
        cases hf : extOutBoxes.find? (fun p => p.1 == b.sym) with
        | none => simp [hf] at hget
        | some p =>
          simp only [hf, Option.map_some, Option.some.injEq] at hget; subst hget
          have hpMem := List.mem_of_find?_eq_some hf
          have hpEq : p.1 = b.sym := by have := List.find?_some hf; exact beq_iff_eq.mp this
          have hfbB : spec.findBuffer? p.1 = some b :=
            (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hpEq.symm⟩
          obtain ⟨b', hfb', hlen, hbnd, hsf⟩ := hExtOutProps p.1 p.2 hpMem
          rw [hfbB] at hfb'; simp only [Option.some.injEq] at hfb'; subst hfb'
          obtain ⟨ob, hobLookup, hEvalBox⟩ := hExtOutEval p.1 p.2 hpMem b hfbB
          have hvOut : b.sym ∈ spec.outputs := by
            rw [← hExtOutMap, ← hpEq]; exact List.mem_map.mpr ⟨p, hpMem, rfl⟩
          refine ⟨hsf, hbnd, by rw [hlen, hReq.ranks b hb], ?_⟩
          intro d siv civ hsiv hciv
          obtain ⟨_, hMapOk⟩ := mapM_ok_iff_getElem hEvalBox
          obtain ⟨oi, hoiGet, hoiEval⟩ := hMapOk d siv hsiv
          have hdLt : d < b.dims.length := by
            have := (List.getElem?_eq_some_iff.mp hsiv).1; omega
          simp only [List.getElem?_map, List.getElem?_range hdLt, Option.map_some, Option.some.injEq] at hoiGet
          subst hoiGet
          exact ⟨(some (ob.dim d).min, some (ob.dim d).max), hoiEval,
            hReq.extOut_cov b.sym hvOut ob (hpEq ▸ hobLookup) d civ hciv⟩
      · intro done x rem acc hSplit hAcc b hb hnc box hget
        cases hx : x.constant with
        | none =>
          simp only [hx] at hget
          exact hAcc b hb hnc box hget
        | some cb =>
          simp only [hx] at hget
          have hne : b.sym ≠ x.sym := by
            intro heq
            have hxMem : x ∈ spec.buffers := by rw [hSplit]; simp
            have hEqB : b = x := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
              ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hxMem, heq.symm⟩))
            subst hEqB; simp [hx] at hnc
          rw [getBoxAssoc_set_ne _ _ hne] at hget
          exact hAcc b hb hnc box hget
    -- Main invariant over `sched.order.foldlM`
    let PM (done : List FuncId) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop :=
      (∀ b ∈ spec.buffers, b.constant.isNone = true →
        ∀ box, getBoxAssoc st.1 b.sym = some box →
          BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true ∧
          BoxDimSub fnEnv sanEnv box (reqBox b.sym)) ∧
      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.2 b.sym = some box →
        BoxSafe (OkVarAtScope spec sched san 0) box ∧ BoxDimSub fnEnv sanEnv box (reqBox b.sym))
    have hPM : PM sched.order (rBounds1, rReq1) := by
      refine foldlM_except_inv (f := rootPropagateFunc spec sanFuncs) (P := PM) sched.order
        (initConstRootBounds spec.buffers extOutBoxes, []) (rBounds1, rReq1) ?_ ?_ hFold
      · exact ⟨hInitMono, by simp [getBoxAssoc]⟩
      · intro done fid rem ⟨rb0, rq0⟩ ⟨rb2, rq2⟩ _ ⟨hRb0, hRq0⟩ hStep
        unfold rootPropagateFunc at hStep
        simp only [bind, Except.bind] at hStep
        cases hFindSf : sanFuncs.find? (fun x => x.orig.id == fid) with
        | none => simp [hFindSf] at hStep
        | some sf =>
          simp only [hFindSf] at hStep
          have hsfMem := List.mem_of_find?_eq_some hFindSf
          have hfMem := hsfr.mem_spec sf hsfMem
          split at hStep
          · simp at hStep
          · rename_i rb1 hOutFold
            split at hStep
            · simp at hStep
            · rename_i outBoxes hOutBoxes
              split at hStep
              · simp at hStep
              · rename_i rq1 hInFold
                -- Step A: `rb1` preserves `BoxSafe`, `isBoundedBox`, and `BoxDimSub` on non-constants
                have hRb1 : ∀ b ∈ spec.buffers, b.constant.isNone = true →
                    ∀ box, getBoxAssoc rb1 b.sym = some box →
                      BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true ∧
                      BoxDimSub fnEnv sanEnv box (reqBox b.sym) := by
                  let POutM (_ : List FuncOutput) (rb : List (Var × BoxExpr)) : Prop :=
                    ∀ b ∈ spec.buffers, b.constant.isNone = true →
                      ∀ box, getBoxAssoc rb b.sym = some box →
                        BoxSafe (OkVarAtScope spec sched san 0) box ∧ isBoundedBox box = true ∧
                        BoxDimSub fnEnv sanEnv box (reqBox b.sym)
                  suffices h : POutM sf.orig.outputs rb1 from h
                  refine foldlM_except_inv (P := POutM) sf.orig.outputs rb0 rb1 hRb0 ?_ hOutFold
                  intro doneO o remO rbA rbB _ hA hStepO
                  by_cases hoExt : o.buffer ∈ spec.outputs
                  · simp only [hoExt, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO; exact hA
                  · simp only [hoExt, ↓reduceIte] at hStepO
                    cases hfb : spec.findBuffer? o.buffer with | none => simp [hfb] at hStepO | some bExpr =>
                    simp only [hfb] at hStepO
                    set reqB := (getBoxAssoc rq0 o.buffer).getD (List.replicate bExpr.dims.length emptyIntervalExpr)
                    by_cases hBad : (reqB.length != bExpr.dims.length || !isBoundedBox reqB) = true
                    · simp [hBad] at hStepO
                    · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO
                      have hbExprMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                      have hBndReq : isBoundedBox reqB = true := by
                        cases h0 : isBoundedBox reqB with | true => rfl | false => simp [h0] at hBad
                      have hSafeSubReq : BoxSafe (OkVarAtScope spec sched san 0) reqB ∧ BoxDimSub fnEnv sanEnv reqB (reqBox bExpr.sym) := by
                        cases hrq : getBoxAssoc rq0 o.buffer with
                        | none =>
                          simp only [reqB, hrq, Option.getD_none]
                          refine ⟨boxSafe_replicate_empty _, ?_⟩
                          rw [← hReq.ranks bExpr hbExprMem.1]; exact boxDimSub_emptyReplicate fnEnv sanEnv _
                        | some bx =>
                          simp only [reqB, hrq, Option.getD_some]
                          exact hRq0 bExpr hbExprMem.1 bx (hbExprMem.2 ▸ hrq)
                      intro b hb hnc box hget
                      by_cases hbs : b.sym = o.buffer
                      · rw [hbs, getBoxAssoc_set_self] at hget; simp at hget; subst hget
                        have hbEq : b = bExpr := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                          ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbExprMem.1, hbExprMem.2.trans hbs.symm⟩))
                        subst hbEq; exact ⟨hSafeSubReq.1, hBndReq, hSafeSubReq.2⟩
                      · rw [getBoxAssoc_set_ne _ _ hbs] at hget; exact hA b hb hnc box hget
                -- `outBoxes` properties for `computeInputBounds_dimSub_reqBox`
                have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc rb1 o.buffer) = some outBoxes :=
                  mapM_option_of_except (fun o ob ho => by
                    cases h0 : getBoxAssoc rb1 o.buffer with
                    | none => simp [h0] at ho
                    | some b => simp only [h0, Except.ok.injEq] at ho; subst ho; rfl) hOutBoxes
                obtain ⟨hLenOB, hMapOB⟩ := mapM_option_getElem hOutBoxesOpt
                have hOBProps : ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr),
                    sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
                    BoxSafe (fun _ => True) ob ∧ isBoundedBox ob = true ∧ BoxDimSub fnEnv sanEnv ob (reqBox o.buffer) := by
                  intro j o ob hgo hgob
                  obtain ⟨ob', hob', hget⟩ := hMapOB j o hgo
                  rw [hgob, Option.some.injEq] at hob'; subst hob'
                  have hoMem := List.mem_of_getElem? hgo
                  obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
                  have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                  have hbNotConst : b.constant.isNone = true := by
                    cases hc : b.constant with
                    | none => rfl
                    | some cb =>
                      exact absurd hbMem.2.symm ((hv.buffers_disjoint_args_lets b hbMem.1).2.2 (by simp [hc]) sf.orig hfMem o hoMem)
                  obtain ⟨hSf, hBnd, hSub⟩ := hRb1 b hbMem.1 hbNotConst ob (hbMem.2 ▸ hget)
                  exact ⟨boxSafe_true_of_okVar hSf, hBnd, hbMem.2 ▸ hSub⟩
                -- Helper: `unionBoxAssoc` preserves `BoxSafe` and `BoxDimSub`
                have hUnionMono : ∀ (rqA : List (Var × BoxExpr)) (inBuf : BufferExpr) (addBox : BoxExpr),
                    inBuf ∈ spec.buffers →
                    (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rqA b.sym = some box →
                      BoxSafe (OkVarAtScope spec sched san 0) box ∧ BoxDimSub fnEnv sanEnv box (reqBox b.sym)) →
                    BoxSafe (OkVarAtScope spec sched san 0) addBox →
                    BoxDimSub fnEnv sanEnv addBox (reqBox inBuf.sym) →
                    ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) b.sym = some box →
                      BoxSafe (OkVarAtScope spec sched san 0) box ∧ BoxDimSub fnEnv sanEnv box (reqBox b.sym) := by
                  intro rqA inBuf addBox hInBufMem hA hAddSafe hAddSub b hb box hget
                  by_cases hbs : b.sym = inBuf.sym
                  · have hbEq : b = inBuf := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                      ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, hbs.symm⟩))
                    subst hbEq
                    rw [getBoxAssoc_union_self] at hget
                    cases hprev : getBoxAssoc rqA b.sym with
                    | none => simp only [hprev, Option.some.injEq] at hget; subst hget; exact ⟨hAddSafe, hAddSub⟩
                    | some prev =>
                      simp only [hprev, Option.some.injEq] at hget; subst hget
                      obtain ⟨hPSafe, hPSub⟩ := hA b hb prev hprev
                      exact ⟨boxUnion_safe hPSafe hAddSafe,
                        boxDimSub_boxUnion (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hPSub hAddSub⟩
                  · rw [getBoxAssoc_union_ne _ _ hbs] at hget; exact hA b hb box hget
                -- Step B: `rq1` preserves `BoxSafe` and `BoxDimSub`
                have hRq1 : ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq1 b.sym = some box →
                    BoxSafe (OkVarAtScope spec sched san 0) box ∧ BoxDimSub fnEnv sanEnv box (reqBox b.sym) := by
                  let PInM (_ : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
                    ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq b.sym = some box →
                      BoxSafe (OkVarAtScope spec sched san 0) box ∧ BoxDimSub fnEnv sanEnv box (reqBox b.sym)
                  suffices h : PInM sf.inputs rq1 from h
                  refine foldlM_except_inv (P := PInM) sf.inputs rq0 rq1 hRq0 ?_ hInFold
                  intro doneI sinp remI rqA rqB hSplitI hA hStepI
                  have hsinpMem : sinp ∈ sf.inputs := by rw [hSplitI]; simp
                  cases hfb : spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hStepI | some inBuf =>
                  simp only [hfb] at hStepI
                  have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                  set rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
                  have hRawSafe : BoxSafe (OkVarAtScope spec sched san 0) rawIn :=
                    computeInputBounds_safe_at_scope hv hsfr hRootLt hsfMem hsinpMem (fun ob hob => by
                      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hob
                      have hjO : j < sf.orig.outputs.length := by omega
                      obtain ⟨ob', hob', hget⟩ := hMapOB j sf.orig.outputs[j] (List.getElem?_eq_getElem hjO)
                      rw [List.getElem?_eq_getElem hj, hgj, Option.some.injEq] at hob'; subst hob'
                      obtain ⟨b, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hjO)
                      have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
                      have hncO : b.constant.isNone = true := by
                        cases hc : b.constant with | none => rfl | some _ =>
                        exact absurd hbM.2.symm ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hc]) sf.orig hfMem _ (List.getElem_mem hjO))
                      exact (hRb1 b hbM.1 hncO ob (hbM.2 ▸ hget)).1)
                  have hRawDimSub := computeInputBounds_dimSub_reqBox hv hsfr hEv hExt hInit hSound
                    (fun _ _ => rfl) hReq hsfMem hLenOB hOBProps hsinpMem
                  by_cases hInt : (!(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone) = true
                  · simp only [hInt, ↓reduceIte] at hStepI
                    by_cases hBad : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true
                    · simp [hBad] at hStepI
                    · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepI; subst hStepI
                      have hRawLen : rawIn.length = inBuf.dims.length := by
                        cases h0 : (rawIn.length != inBuf.dims.length) with
                        | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
                      exact hUnionMono rqA inBuf rawIn hInBufMem.1 hA hRawSafe
                        ⟨by rw [hRawLen, hReq.ranks inBuf hInBufMem.1], hInBufMem.2 ▸ hRawDimSub⟩
                  · simp only [hInt, Bool.false_eq_true, ↓reduceIte] at hStepI
                    split_ifs at hStepI with hBad
                    · simp only [Except.ok.injEq] at hStepI; subst hStepI
                      have hRawLenLe : rawIn.length ≤ (reqBox inBuf.sym).length := by
                        rw [hReq.ranks inBuf hInBufMem.1]
                        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinpMem
                        have hkO : k < sf.orig.inputs.length := by rw [← hsfr.inputs_len sf hsfMem]; exact hk
                        obtain ⟨hOrig, hLenB, _⟩ := hsfr.inputs_safe sf hsfMem k sinp sf.orig.inputs[k]
                          (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
                        obtain ⟨b', hfb', hLeB, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig (hOrig ▸ List.getElem_mem hkO)
                        rw [hfb] at hfb'; simp only [Option.some.injEq] at hfb'; subst hfb'
                        have hCLen : rawIn.length = sinp.bounds.length := by simp [rawIn, computeInputBounds, SanitizedFuncInput.toFuncInput]
                        rw [← hOrig] at hLenB
                        omega
                      have hPadSub : BoxDimSub fnEnv sanEnv (padBoxEmpty inBuf.dims.length rawIn) (reqBox inBuf.sym) := by
                        rw [← hReq.ranks inBuf hInBufMem.1]
                        exact boxDimSub_padBoxEmpty hRawLenLe (hInBufMem.2 ▸ hRawDimSub)
                      exact hUnionMono rqA inBuf (padBoxEmpty inBuf.dims.length rawIn) hInBufMem.1 hA
                        (boxSafe_padBoxEmpty hRawSafe) hPadSub
                -- Step C: padded copy step in `hStep`
                cases hk : sf.orig.kind with
                | call _ _ _ =>
                  simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                  exact ⟨hRb1, hRq1⟩
                | copy copyOp isPadded =>
                  cases isPadded with
                  | false =>
                    simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                    exact ⟨hRb1, hRq1⟩
                  | true =>
                    cases hsi : sf.inputs with
                    | nil => simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hRb1, hRq1⟩
                    | cons s0 r0 =>
                      cases r0 with
                      | nil => simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hRb1, hRq1⟩
                      | cons padInp r1 =>
                        cases r1 with
                        | cons _ _ => simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hRb1, hRq1⟩
                        | nil =>
                          cases hobL : outBoxes with
                          | nil => simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hRb1, hRq1⟩
                          | cons ob rOB =>
                            cases rOB with
                            | cons _ _ => simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hRb1, hRq1⟩
                            | nil =>
                              simp only [hk, hsi, hobL] at hStep
                              cases hfbP : spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hStep | some padBuf =>
                              simp only [hfbP] at hStep
                              set padDemand := ob.take padBuf.dims.length
                              by_cases hBadP : (padDemand.length != padBuf.dims.length || !isBoundedBox padDemand) = true
                              · simp [hBadP] at hStep
                              · simp only [hBadP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStep
                                rcases hStep with ⟨rfl, rfl⟩
                                have hPadBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                                have hPadLen : padDemand.length = padBuf.dims.length := by
                                  cases h0 : (padDemand.length != padBuf.dims.length) with
                                  | true => simp [h0] at hBadP | false => exact bne_eq_false_iff_eq.mp h0
                                -- Extract the single output `o` of `sf.orig`
                                have hOut1 : sf.orig.outputs.length = 1 := by rw [← hLenOB, hobL]; rfl
                                cases hfOut : sf.orig.outputs with
                                | nil => simp [hfOut] at hOut1
                                | cons o rO =>
                                  cases rO with
                                  | cons _ _ => simp [hfOut] at hOut1
                                  | nil =>
                                    have hO0 : sf.orig.outputs[0]? = some o := by rw [hfOut]; rfl
                                    have hOb0 : outBoxes[0]? = some ob := by rw [hobL]; rfl
                                    obtain ⟨_, _, hObSub⟩ := hOBProps 0 o ob hO0 hOb0
                                    have hObSafe : BoxSafe (OkVarAtScope spec sched san 0) ob := by
                                      obtain ⟨ob', hob', hget⟩ := hMapOB 0 o hO0
                                      rw [hOb0, Option.some.injEq] at hob'; subst hob'
                                      obtain ⟨bO, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by rw [hfOut]; simp)
                                      have hbOM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
                                      have hncO : bO.constant.isNone = true := by
                                        cases hc : bO.constant with | none => rfl | some _ =>
                                        exact absurd hbOM.2.symm ((hv.buffers_disjoint_args_lets bO hbOM.1).2.2 (by simp [hc]) sf.orig hfMem o (by rw [hfOut]; simp))
                                      exact (hRb1 bO hbOM.1 hncO ob (hbOM.2 ▸ hget)).1
                                    have hOrigPadGet : sf.orig.inputs[1]? = some padInp.orig := by
                                      have h1 : sf.inputs[1]? = some padInp := by rw [hsi]; rfl
                                      have hlenI := hsfr.inputs_len sf hsfMem
                                      have hlt1 : 1 < sf.orig.inputs.length := by rw [← hlenI, hsi]; simp
                                      obtain ⟨hOrigP, _⟩ := hsfr.inputs_safe sf hsfMem 1 padInp sf.orig.inputs[1] h1 (List.getElem?_eq_getElem hlt1)
                                      rw [hOrigP]; exact List.getElem?_eq_getElem hlt1
                                    have hPadSub : BoxDimSub fnEnv sanEnv padDemand (reqBox padBuf.sym) := by
                                      refine ⟨by rw [hPadLen, hReq.ranks padBuf hPadBufMem.1], fun d siv civ hsiv hciv => ?_⟩
                                      have hdLt : d < padBuf.dims.length := by
                                        have := (List.getElem?_eq_some_iff.mp hsiv).1; omega
                                      have hTake : padDemand[d]? = ob[d]? := by simp [padDemand, hdLt]
                                      rw [hTake] at hsiv
                                      have hdLtOb : d < ob.length := (List.getElem?_eq_some_iff.mp hsiv).1
                                      have hdLtReqO : d < (reqBox o.buffer).length := by rw [← hObSub.1]; exact hdLtOb
                                      obtain ⟨oi, hoiEval, hoiSub⟩ := hObSub.2 d siv (reqBox o.buffer)[d] hsiv (List.getElem?_eq_getElem hdLtReqO)
                                      have hCovP := hReq.padded_cov sf.orig hfMem copyOp hk o (by rw [hfOut]; simp)
                                        padInp.orig hOrigPadGet d (reqBox o.buffer)[d] civ
                                        (List.getElem?_eq_getElem hdLtReqO) (hPadBufMem.2 ▸ hciv)
                                      exact ⟨oi, hoiEval, optIntervalSubset_trans hoiSub hCovP⟩
                                    exact ⟨hRb1, hUnionMono rq1 padBuf padDemand hPadBufMem.1 hRq1 (boxSafe_take hObSafe _) hPadSub⟩
    -- Certify `finalizeRootBounds` preserves `BoxDimSub`
    obtain ⟨hRb1M, hRq1M⟩ := hPM
    let PFinM (_ : List BufferExpr) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop :=
      (∀ b ∈ spec.buffers, b.constant.isNone = true →
        ∀ box, getBoxAssoc st.1 b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym)) ∧
      (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.2 b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym))
    have hFinM : PFinM spec.buffers (rBounds, rReqBounds) := by
      rw [← hRun]; unfold finalizeRootBounds
      apply foldl_inv (P := PFinM) spec.buffers (rBounds1, rReq1)
      · exact ⟨fun b hb hnc box hg => (hRb1M b hb hnc box hg).2.2,
               fun b hb box hg => (hRq1M b hb box hg).2⟩
      · intro done x rem ⟨rbA, rqA⟩ hSplit ⟨h1, h2⟩
        have hxMem : x ∈ spec.buffers := by rw [hSplit]; simp
        by_cases hIn : x.sym ∈ spec.inputs
        · simp only [hIn, ↓reduceIte]
          set reqB := (getBoxAssoc rqA x.sym).getD (List.replicate x.dims.length emptyIntervalExpr)
          have hReqSub : BoxDimSub fnEnv sanEnv reqB (reqBox x.sym) := by
            cases hq : getBoxAssoc rqA x.sym with
            | none =>
              simp only [reqB, hq, Option.getD_none]
              rw [← hReq.ranks x hxMem]; exact boxDimSub_emptyReplicate fnEnv sanEnv _
            | some bx => simp only [reqB, hq, Option.getD_some]; exact h2 x hxMem bx hq
          refine ⟨fun b hb hnc box hg => ?_, fun b hb box hg => ?_⟩
          · by_cases hbs : b.sym = x.sym
            · rw [hbs, getBoxAssoc_set_self] at hg; simp at hg; subst hg; rw [hbs]; exact hReqSub
            · rw [getBoxAssoc_set_ne _ _ hbs] at hg; exact h1 b hb hnc box hg
          · by_cases hbs : b.sym = x.sym
            · rw [hbs, getBoxAssoc_set_self] at hg; simp at hg; subst hg; rw [hbs]; exact hReqSub
            · rw [getBoxAssoc_set_ne _ _ hbs] at hg; exact h2 b hb box hg
        · simp only [hIn, ↓reduceIte]
          by_cases hConst : x.constant.isSome = true
          · simp only [hConst, ↓reduceIte]
            set reqB := (getBoxAssoc rqA x.sym).getD (List.replicate x.dims.length emptyIntervalExpr)
            have hReqSub : BoxDimSub fnEnv sanEnv reqB (reqBox x.sym) := by
              cases hq : getBoxAssoc rqA x.sym with
              | none =>
                simp only [reqB, hq, Option.getD_none]
                rw [← hReq.ranks x hxMem]; exact boxDimSub_emptyReplicate fnEnv sanEnv _
              | some bx => simp only [reqB, hq, Option.getD_some]; exact h2 x hxMem bx hq
            refine ⟨h1, fun b hb box hg => ?_⟩
            by_cases hbs : b.sym = x.sym
            · rw [hbs, getBoxAssoc_set_self] at hg; simp at hg; subst hg; rw [hbs]; exact hReqSub
            · rw [getBoxAssoc_set_ne _ _ hbs] at hg; exact h2 b hb box hg
          · simp only [hConst, Bool.false_eq_true, ↓reduceIte]
            cases hGetX : getBoxAssoc rbA x.sym with
            | some _ => exact ⟨h1, h2⟩
            | none =>
              refine ⟨fun b hb hnc box hg => ?_, h2⟩
              by_cases hbs : b.sym = x.sym
              · rw [hbs, getBoxAssoc_set_self] at hg; simp at hg; subst hg
                rw [hbs, ← hReq.ranks x hxMem]; exact boxDimSub_emptyReplicate fnEnv sanEnv _
              · rw [getBoxAssoc_set_ne _ _ hbs] at hg; exact h1 b hb hnc box hg
    obtain ⟨hRbSub, hRqSub⟩ := hFinM
    refine ⟨hRbSub, fun b hb _ rqBox hg => hRqSub b hb rqBox hg, ?_⟩
    intro sf hsf outBoxes hMapOB sinp hsinp
    obtain ⟨hLenOB, hGetOB⟩ := mapM_option_getElem hMapOB
    have hfMem := hsfr.mem_spec sf hsf
    apply computeInputBounds_dimSub_reqBox hv hsfr hEv hExt hInit hSound (fun _ _ => rfl) hReq hsf hLenOB _ hsinp
    intro j o ob hgo hgob
    obtain ⟨ob', hob', hget⟩ := hGetOB j o hgo
    rw [hgob, Option.some.injEq] at hob'; subst hob'
    have hoMem := List.mem_of_getElem? hgo
    obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotIn : b.sym ∉ spec.inputs := fun hi => by
      obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi
      exact hNoP sf.orig hfMem o hoMem hbMem.2.symm
    have hNotConst : b.constant.isNone = true := by
      cases hc : b.constant with | none => rfl | some _ =>
      exact absurd hbMem.2.symm ((hv.buffers_disjoint_args_lets b hbMem.1).2.2 (by simp [hc]) sf.orig hfMem o hoMem)
    obtain ⟨box', hbox', _, hSf', hBnd'⟩ := hProps.2.2.1 b hbMem.1
    have hgetB : getBoxAssoc rBounds b.sym = some ob := hbMem.2 ▸ hget
    rw [hgetB, Option.some.injEq] at hbox'; subst hbox'
    exact ⟨boxSafe_true_of_okVar hSf', hBnd' hNotIn, hbMem.2 ▸ hRbSub b hbMem.1 hNotConst ob hgetB⟩

/-! ### Section 3a: Single-Loop Analysis Certification & Monotonicity -/

theorem boxEvalCovers_refl (fnEnv : PureExprEnv) (env : Env) (b : BoxExpr) :
    BoxEvalCovers fnEnv env b b := by
  intro e1 e2 h1 h2 c hc; rw [h1, Except.ok.injEq] at h2; subst h2; exact hc

theorem boxEvalCovers_emptyReplicate {fnEnv : PureExprEnv} {env : Env} {parBox : BoxExpr} :
    BoxEvalCovers fnEnv env (List.replicate parBox.length emptyIntervalExpr) parBox := by
  intro eSub ePar hSub hPar c hc
  obtain ⟨hLenS, hMapS⟩ := evalPureBox_getElem?_ok hSub
  obtain ⟨hLenP, _⟩ := evalPureBox_getElem?_ok hPar
  cases hLen : parBox.length with
  | zero =>
    have hP0 : ePar = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst hP0; intro d lo hi hd; simp at hd
  | succ m =>
    have h0 : (List.replicate parBox.length emptyIntervalExpr)[0]? = some emptyIntervalExpr := by
      simp [hLen]
    obtain ⟨oi, hoiGet, hoiEval⟩ := hMapS 0 emptyIntervalExpr h0
    have hEmptyEv : evalPureInterval fnEnv env emptyIntervalExpr = .ok (some 1, some 0) :=
      (evalPureInterval_iff ..).mpr ⟨evalPureInt_const fnEnv env 1, evalPureInt_const fnEnv env 0⟩
    rw [hEmptyEv, Except.ok.injEq] at hoiEval; subst hoiEval
    have hc0 := hc 0 (some 1) (some 0) hoiGet
    simp at hc0; omega

theorem boxEvalCovers_set_intersect {fnEnv : PureExprEnv} {env : Env}
    {parBox : BoxExpr} {dim : Nat} {piv tile : IntervalExpr}
    (hGet : parBox[dim]? = some piv)
    (hPivBnd : isBoundedInterval piv = true) (hTileBnd : isBoundedInterval tile = true)
    (hPivSafe : IntervalSafe (fun _ => True) piv) (hTileSafe : IntervalSafe (fun _ => True) tile) :
    BoxEvalCovers fnEnv env (parBox.set dim (IntervalExpr.intersect piv tile)) parBox := by
  intro eCur ePar hCur hPar c hc
  obtain ⟨hLenC, hMapC⟩ := evalPureBox_getElem?_ok hCur
  obtain ⟨hLenP, hMapP⟩ := evalPureBox_getElem?_ok hPar
  intro d lo hi hd
  have hltP : d < parBox.length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
  have hltDim : dim < parBox.length := (List.getElem?_eq_some_iff.mp hGet).1
  by_cases hdeq : d = dim
  · subst hdeq
    have hSetGet : (parBox.set d (IntervalExpr.intersect piv tile))[d]? = some (IntervalExpr.intersect piv tile) := by
      simp [hltDim]
    obtain ⟨oiC, hoiC, hEvC⟩ := hMapC d _ hSetGet
    obtain ⟨loA, hiA, loB, hiB, hEvPiv, _, hEqI⟩ :=
      evalPureInterval_intersect_inv hPivBnd hTileBnd hPivSafe hTileSafe hEvC
    obtain ⟨oiP, hoiP, hEvP⟩ := hMapP d piv hGet
    rw [hd, Option.some.injEq] at hoiP; subst hoiP
    rw [hEvPiv, Except.ok.injEq] at hEvP; rcases Prod.mk.inj hEvP with ⟨rfl, rfl⟩
    have hcI : OptIntervalContains oiC (c.getD d 0) := by rcases oiC with ⟨lC, hC⟩; exact hc d lC hC hoiC
    rw [hEqI] at hcI
    exact ((optIntervalIntersect_contains_iff ..).mp hcI).1
  · have hSetGet : (parBox.set dim (IntervalExpr.intersect piv tile))[d]? = some parBox[d] := by
      rw [List.getElem?_set_ne (Ne.symm hdeq), List.getElem?_eq_getElem hltP]
    obtain ⟨oiC, hoiC, hEvC⟩ := hMapC d parBox[d] hSetGet
    obtain ⟨oiP, hoiP, hEvP⟩ := hMapP d parBox[d] (List.getElem?_eq_getElem hltP)
    rw [hd, Option.some.injEq] at hoiP; subst hoiP
    rw [hEvC, Except.ok.injEq] at hEvP; subst hEvP
    exact hc d lo hi hoiC

theorem idxOf?_filter_lt {α : Type} [BEq α] [LawfulBEq α] {p : α → Bool} :
    ∀ {l : List α} {a b : α} {ia ib : Nat},
      l.Nodup →
      idxOf? l a = some ia → idxOf? l b = some ib → ia < ib →
      p a = true → p b = true →
      ∃ ja jb, idxOf? (l.filter p) a = some ja ∧ idxOf? (l.filter p) b = some jb ∧ ja < jb
  | [], _, _, _, _, _, ha, _, _, _, _ => by simp [idxOf?] at ha
  | x :: rest, a, b, ia, ib, hnd, ha, hb, hlt, hpa, hpb => by
    simp only [List.nodup_cons] at hnd
    have hEqA : (x == a) = true ↔ x = a := beq_iff_eq
    have hEqB : (x == b) = true ↔ x = b := beq_iff_eq
    unfold idxOf? at ha hb
    simp only [List.filter_cons]
    by_cases hxa : x = a
    · subst hxa
      simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at ha; subst ha
      have hne : x ≠ b := by
        intro heq; subst heq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hb; omega
      have hbf : (x == b) = false := beq_false_of_ne hne
      simp only [hbf, Bool.false_eq_true, ↓reduceIte] at hb
      cases hrb : idxOf? rest b with
      | none => simp [hrb] at hb
      | some ib' =>
        have hbMem : b ∈ rest := List.mem_of_getElem? (idxOf?_some_getElem? hrb)
        have hbFilt : b ∈ rest.filter p := List.mem_filter.mpr ⟨hbMem, hpb⟩
        have hndF : (rest.filter p).Nodup := hnd.2.filter p
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hbFilt
        have hIdxB := idxOf?_eq_some_of_nodup hndF (by rw [List.getElem?_eq_getElem hk, hgk])
        simp only [hpa, ↓reduceIte]
        refine ⟨0, k + 1, by simp [idxOf?], ?_, Nat.zero_lt_succ k⟩
        unfold idxOf?; simp only [hbf, Bool.false_eq_true, ↓reduceIte, hIdxB, Option.map_some]
    · have haf : (x == a) = false := beq_false_of_ne hxa
      simp only [haf, Bool.false_eq_true, ↓reduceIte] at ha
      cases hra : idxOf? rest a with
      | none => simp [hra] at ha
      | some ia' =>
        simp only [hra, Option.map_some, Option.some.injEq] at ha
        by_cases hxb : x = b
        · subst hxb; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hb; omega
        · have hbf : (x == b) = false := beq_false_of_ne hxb
          simp only [hbf, Bool.false_eq_true, ↓reduceIte] at hb
          cases hrb : idxOf? rest b with
          | none => simp [hrb] at hb
          | some ib' =>
            simp only [hrb, Option.map_some, Option.some.injEq] at hb
            obtain ⟨ja, jb, hja, hjb, hjlt⟩ :=
              idxOf?_filter_lt hnd.2 hra hrb (by omega) hpa hpb
            cases hpx : p x with
            | false => exact ⟨ja, jb, hja, hjb, hjlt⟩
            | true =>
              refine ⟨ja + 1, jb + 1, ?_, ?_, by omega⟩
              · unfold idxOf?; simp only [haf, Bool.false_eq_true, ↓reduceIte, hja, Option.map_some]
              · unfold idxOf?; simp only [hbf, Bool.false_eq_true, ↓reduceIte, hjb, Option.map_some]

/-- Certification of `analyzeOneLoop` (safety, boundedness, `loopBounds_covers_crops`,
    `scopeBounds_complete`, and `scopeBounds_rel_parent`). -/
theorem analyzeOneLoop_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {r : LoopRef} {step mw : Expr} {parentBounds : List (Var × BoxExpr)} {sa : ScopeAnalysis}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hStepSafe : ExprSafe (OkVarAtScope spec sched san 0) step)
    (hParComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parentBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hRun : analyzeOneLoop spec sched sanFuncs r step mw parentBounds = .ok sa) :
    sa.ref = r ∧ sa.loopVar = sched.loopVar r ∧ sa.step = step ∧ sa.maxWorkers = mw ∧
    IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) sa.loopBounds ∧
    isBoundedInterval sa.loopBounds = true ∧
    -- `loopBounds_covers_crops` at `r`
    (∀ buf dim, (buf, dim) ∈ sched.loopCrops r →
      ∀ parBox piv, getBoxAssoc parentBounds buf = some parBox → parBox[dim]? = some piv →
        ∀ fnEnv env lbLo lbHi,
          evalPureInterval fnEnv env sa.loopBounds = .ok (some lbLo, some lbHi) →
          ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
            OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)) ∧
    -- `scopeBounds_complete` at `r`
    (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc sa.bounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san r) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
    -- `scopeBounds_rel_parent` at `r`
    (∀ b ∈ spec.buffers, ∀ parBox curBox,
      getBoxAssoc parentBounds b.sym = some parBox →
      getBoxAssoc sa.bounds b.sym = some curBox →
      (b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox) ∧
      (∀ dim, (b.sym, dim) ∈ sched.loopCrops r →
        ∃ piv, parBox[dim]? = some piv ∧
          let tile : IntervalExpr :=
            ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
          curBox = parBox.set dim (IntervalExpr.intersect piv tile)) ∧
      ((∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
        (b.sym ∈ spec.outputs ∨
          ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (sched.computeAt f.id)) →
        curBox = parBox) ∧
      (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
        (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
        ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (sched.computeAt f.id) →
          ∀ sg ∈ sanFuncs, sg.orig.id ∈ sched.loopFuncs r →
            ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc sa.bounds o.buffer) = some outBoxes →
              (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                  ∃ eRaw ePar, evalPureBox fnEnv env rawIn = .ok eRaw ∧
                    evalPureBox fnEnv env parBox = .ok ePar ∧
                    ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox ePar c →
                      MathBuf.CoordInOptBox eCur c) ∧
              (∀ copyOp o ob padInp,
                sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                  ∃ ePad ePar, evalPureBox fnEnv env (ob.take b.dims.length) = .ok ePad ∧
                    evalPureBox fnEnv env parBox = .ok ePar ∧
                    ∀ c : Coord, MathBuf.CoordInOptBox ePad c → MathBuf.CoordInOptBox ePar c →
                      MathBuf.CoordInOptBox eCur c)) ∧
      (b.sym ∉ spec.outputs → (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
        (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
        curBox = parBox ∨ curBox = List.replicate b.dims.length emptyIntervalExpr)) := by
  have hrNe0 : r ≠ 0 := Nat.ne_of_gt hr1
  have hParAnc : spec.loops.Ancestor (spec.loops.parentOf r) r :=
    LoopNest.Ancestor.step hrNe0 (LoopNest.Ancestor.refl _)
  have hRootAnc : spec.loops.Ancestor 0 r := LoopNest.root_ancestor hv.tree_wf hrLt
  obtain ⟨hCropsNe, hCropsNodup, hCropsValid⟩ := hv.loopCrops_valid r hr1 hrLt
  have hLFEq : sched.loopFuncs r = sched.order.filter (fun fid => spec.loops.isAncestor r (sched.computeAt fid)) :=
    hv.loopFuncs_eq r hrLt
  have hLFNodup : (sched.loopFuncs r).Nodup := by rw [hLFEq]; exact hv.order_nodup.filter _
  -- Tile interval safety & boundedness
  set tile : IntervalExpr := ⟨some (.var (sched.loopVar r)), some (.sub (.add (.var (sched.loopVar r)) step) (.const 1))⟩
  have hTileBnd : isBoundedInterval tile = true := rfl
  have hLvOk : OkVarAtScope spec sched san r (sched.loopVar r) :=
    okVarAtScope_loopVar hv hwf hInit hr1 hrLt
  have hStepR : ExprSafe (OkVarAtScope spec sched san r) step :=
    exprSafe_mono (fun _ => okVarAtScope_mono hRootAnc) hStepSafe
  have hTileSafe : IntervalSafe (OkVarAtScope spec sched san r) tile := by
    refine ⟨fun e he => ?_, fun e he => ?_⟩
    · simp only [tile, Option.some.injEq] at he; subst he
      exact ⟨rfl, rfl, fun v hvm => by simp [exprMentionsVar] at hvm; subst hvm; exact hLvOk⟩
    · simp only [tile, Option.some.injEq] at he; subst he
      refine ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStepR.1],
              by simp [Expr.sub, Expr.add, exprHasNoBufField, hStepR.2.1], fun v hvm => ?_⟩
      simp only [Expr.sub, Expr.add, exprMentionsVar, Bool.or_eq_true, beq_iff_eq, Bool.or_false] at hvm
      rcases hvm with rfl | hms
      · exact hLvOk
      · exact hStepR.2.2 v hms
  -- Unpack `analyzeOneLoop`
  unfold analyzeOneLoop at hRun
  simp only [bind, Except.bind] at hRun
  split at hRun
  · simp at hRun
  · rename_i lBounds? hFoldLB
    split at hRun
    · rename_i lb
      split at hRun
      · simp at hRun
      · rename_i curBounds0 hFoldCB0
        split at hRun
        · simp at hRun
        · rename_i pFin hFoldLF
          rcases pFin with ⟨curBounds, reqFin⟩
          simp only [Except.ok.injEq] at hRun; subst hRun
          · -- 1. Certify `hFoldLB` (`loopBounds`)
            let PLB (done : List (Var × Nat)) (acc? : Option IntervalExpr) : Prop :=
              (done = [] → acc? = none) ∧
              (done ≠ [] → ∃ acc, acc? = some acc ∧
                IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) acc ∧
                isBoundedInterval acc = true ∧
                ∀ buf dim, (buf, dim) ∈ done →
                  ∀ parBox piv, getBoxAssoc parentBounds buf = some parBox → parBox[dim]? = some piv →
                    ∀ fnEnv env lbLo lbHi,
                      evalPureInterval fnEnv env acc = .ok (some lbLo, some lbHi) →
                      ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                        OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi))
            have hLBInv : PLB (sched.loopCrops r) (some lb) := by
              refine foldlM_except_inv (P := PLB) (sched.loopCrops r) none (some lb) ?_ ?_ hFoldLB
              · exact ⟨fun _ => rfl, fun h => absurd rfl h⟩
              · intro done p rem acc? acc?' hSplit ⟨hNil, hNe⟩ hStep
                rcases p with ⟨buf, dim⟩
                have hpMem : (buf, dim) ∈ sched.loopCrops r := by rw [hSplit]; simp
                obtain ⟨_, b, _, hfb, _, _, _, _⟩ := hCropsValid buf dim hpMem
                have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                cases hpb : getBoxAssoc parentBounds buf with | none => simp [hpb] at hStep | some pb =>
                simp only [hpb] at hStep
                cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
                simp only [hpiv] at hStep
                by_cases hBad : (!isBoundedInterval piv) = true
                · simp [hBad] at hStep
                · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst hStep
                  have hPivBnd : isBoundedInterval piv = true := by
                    cases h0 : isBoundedInterval piv with | true => rfl | false => simp [h0] at hBad
                  obtain ⟨pb', hpb', _, hPbSafe, _⟩ := hParComplete b hbMem.1
                  have hpbB : getBoxAssoc parentBounds b.sym = some pb := hbMem.2 ▸ hpb
                  rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
                  have hPivSafe : IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) piv :=
                    hPbSafe piv (List.mem_of_getElem? hpiv)
                  refine ⟨fun h => by simp at h, fun _ => ?_⟩
                  cases hAcc : acc? with
                  | none =>
                    have hDoneNil : done = [] := by
                      by_contra hne
                      obtain ⟨a, ha, _⟩ := hNe hne; rw [hAcc] at ha; simp at ha
                    subst hDoneNil
                    refine ⟨piv, rfl, hPivSafe, hPivBnd, fun buf' dim' hmem parBox' piv' hpb2 hpiv2 fnEnv env lbLo lbHi hEv => ?_⟩
                    simp only [List.nil_append, List.mem_singleton, Prod.mk.injEq] at hmem
                    rcases hmem with ⟨rfl, rfl⟩
                    rw [hpb, Option.some.injEq] at hpb2; subst hpb2
                    rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2
                    exact ⟨lbLo, lbHi, hEv, optIntervalSubset_refl _⟩
                  | some acc =>
                    have hDoneNe : done ≠ [] := by intro h; rw [hNil h] at hAcc; simp at hAcc
                    obtain ⟨acc0, hAcc0, hAccSafe, hAccBnd, hAccCov⟩ := hNe hDoneNe
                    rw [hAcc, Option.some.injEq] at hAcc0; subst hAcc0
                    refine ⟨emptyAwareIntervalUnion acc piv, rfl,
                      intervalSafe_emptyAwareIntervalUnion hAccSafe hPivSafe,
                      isBoundedInterval_emptyAwareIntervalUnion hAccBnd hPivBnd, ?_⟩
                    intro buf' dim' hmem parBox' piv' hpb2 hpiv2 fnEnv env lbLo lbHi hEv
                    have hAccSafeT : IntervalSafe (fun _ => True) acc :=
                      ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hAccSafe.1 e he),
                       fun e he => exprSafe_mono (fun _ _ => trivial) (hAccSafe.2 e he)⟩
                    have hPivSafeT : IntervalSafe (fun _ => True) piv :=
                      ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hPivSafe.1 e he),
                       fun e he => exprSafe_mono (fun _ _ => trivial) (hPivSafe.2 e he)⟩
                    obtain ⟨loA, hiA, loB, hiB, hEvA, hEvB, hEqU⟩ :=
                      evalPureInterval_emptyAwareIntervalUnion_inv hAccBnd hPivBnd hAccSafeT hPivSafeT hEv
                    have hSubA : OptIntervalSubset (some loA, some hiA) (some lbLo, some lbHi) := by
                      rw [hEqU]; unfold optIntervalEmptyAwareUnion
                      by_cases h1 : hiA < loA
                      · exact Or.inl ⟨loA, hiA, rfl, rfl, h1⟩
                      · simp only [h1, ↓reduceIte]
                        by_cases h2 : hiB < loB
                        · simp only [h2, ↓reduceIte]; exact optIntervalSubset_refl _
                        · simp only [h2, ↓reduceIte]; exact Or.inr ⟨by simp, by simp⟩
                    have hSubB : OptIntervalSubset (some loB, some hiB) (some lbLo, some lbHi) := by
                      rw [hEqU]; unfold optIntervalEmptyAwareUnion
                      by_cases h1 : hiA < loA
                      · simp only [h1, ↓reduceIte]; exact optIntervalSubset_refl _
                      · simp only [h1, ↓reduceIte]
                        by_cases h2 : hiB < loB
                        · exact Or.inl ⟨loB, hiB, rfl, rfl, h2⟩
                        · simp only [h2, ↓reduceIte]; exact Or.inr ⟨by simp, by simp⟩
                    rcases List.mem_append.mp hmem with hInD | hEqP
                    · obtain ⟨pLo, pHi, hEvP, hSubP⟩ := hAccCov buf' dim' hInD parBox' piv' hpb2 hpiv2 fnEnv env loA hiA hEvA
                      exact ⟨pLo, pHi, hEvP, optIntervalSubset_trans hSubP hSubA⟩
                    · simp only [List.mem_singleton, Prod.mk.injEq] at hEqP
                      rcases hEqP with ⟨rfl, rfl⟩
                      rw [hpb, Option.some.injEq] at hpb2; subst hpb2
                      rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2
                      exact ⟨loB, hiB, hEvB, hSubB⟩
            obtain ⟨_, hLBNe⟩ := hLBInv
            obtain ⟨lb0, hLbEq, hLBSafe, hLBBnd, hLBCov⟩ := hLBNe hCropsNe
            simp only [Option.some.injEq] at hLbEq; subst hLbEq
            -- 2. Certify `hFoldCB0` (`curBounds0`)
            let PCB0 (done : List (Var × Nat)) (cb : List (Var × BoxExpr)) : Prop :=
              (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc cb b.sym = some box ∧
                box.length = b.dims.length ∧
                BoxSafe (OkVarAtScope spec sched san r) box ∧
                (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
              (∀ v, (∀ dim, (v, dim) ∉ done) → getBoxAssoc cb v = getBoxAssoc parentBounds v) ∧
              (∀ buf dim, (buf, dim) ∈ done →
                ∃ parBox piv, getBoxAssoc parentBounds buf = some parBox ∧ parBox[dim]? = some piv ∧
                  getBoxAssoc cb buf = some (parBox.set dim (IntervalExpr.intersect piv tile)))
            have hCB0Inv : PCB0 (sched.loopCrops r) curBounds0 := by
              refine foldlM_except_inv (P := PCB0) (sched.loopCrops r) parentBounds curBounds0 ?_ ?_ hFoldCB0
              · refine ⟨fun b hb => ?_, fun _ _ => rfl, by simp⟩
                obtain ⟨box, hbox, hlen, hsf, hbnd⟩ := hParComplete b hb
                exact ⟨box, hbox, hlen, fun iv hiv =>
                  let ⟨a, c⟩ := hsf iv hiv
                  ⟨fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (a e he),
                   fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (c e he)⟩, hbnd⟩
              · intro done p rem cbA cbB hSplit ⟨hCompA, hPresA, hDoneA⟩ hStep
                rcases p with ⟨buf, dim⟩
                have hpMem : (buf, dim) ∈ sched.loopCrops r := by rw [hSplit]; simp
                have hBufNotDone : ∀ d', (buf, d') ∉ done := by
                  intro d' hmem
                  have hnd := hCropsNodup
                  rw [hSplit, List.map_append, List.map_cons, List.nodup_append] at hnd
                  exact hnd.2.2 buf (List.mem_map.mpr ⟨(buf, d'), hmem, rfl⟩) buf List.mem_cons_self rfl
                obtain ⟨fP, bP, hProdP, hfbP, hdLt, _, _, _⟩ := hCropsValid buf dim hpMem
                have hbPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                have hNotInP : bP.sym ∉ spec.inputs := fun hi => by
                  obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP
                  obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid bP.sym hi
                  exact hNoP fP hfP oP hoP (hoEq.trans hbPMem.2.symm)
                cases hpb : getBoxAssoc cbA buf with | none => simp [hpb] at hStep | some pb =>
                simp only [hpb] at hStep
                cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
                simp only [hpiv, Except.ok.injEq] at hStep; subst hStep
                have hPbEqPar : getBoxAssoc parentBounds buf = some pb := by
                  rw [← hPresA buf hBufNotDone, hpb]
                obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hCompA bP hbPMem.1
                have hpbB : getBoxAssoc cbA bP.sym = some pb := hbPMem.2 ▸ hpb
                rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
                have hPivSafe : IntervalSafe (OkVarAtScope spec sched san r) piv :=
                  hPbSafe piv (List.mem_of_getElem? hpiv)
                have hPivBnd : isBoundedInterval piv = true :=
                  List.all_eq_true.mp (hPbBnd hNotInP) piv (List.mem_of_getElem? hpiv)
                have hCropSafe : IntervalSafe (OkVarAtScope spec sched san r) (IntervalExpr.intersect piv tile) :=
                  intervalSafe_intersect hPivSafe hTileSafe
                have hCropBnd : isBoundedInterval (IntervalExpr.intersect piv tile) = true := by
                  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hPivBnd
                  rcases hPivBnd with ⟨⟨la, hla⟩, ⟨ha, hha⟩⟩
                  simp [IntervalExpr.intersect, tile, hla, hha, isBoundedInterval]
                refine ⟨fun b hb => ?_, fun v hv' => ?_, fun buf' dim' hmem => ?_⟩
                · by_cases hbs : b.sym = buf
                  · have hbEq : b = bP := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                      ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbPMem.1, hbPMem.2.trans hbs.symm⟩))
                    subst hbEq
                    refine ⟨pb.set dim (IntervalExpr.intersect piv tile), by rw [hbs, getBoxAssoc_set_self],
                      by simp [hPbLen], ?_, fun _ => ?_⟩
                    · intro iv hiv
                      rcases mem_list_set_imp hiv with hOld | rfl
                      · exact hPbSafe iv hOld
                      · exact hCropSafe
                    · unfold isBoundedBox; rw [List.all_eq_true]
                      intro iv hiv
                      rcases mem_list_set_imp hiv with hOld | rfl
                      · exact List.all_eq_true.mp (hPbBnd hNotInP) iv hOld
                      · exact hCropBnd
                  · rw [getBoxAssoc_set_ne _ _ hbs]; exact hCompA b hb
                · have hne : v ≠ buf := fun heq => hv' dim (heq ▸ List.mem_append_right _ List.mem_cons_self)
                  rw [getBoxAssoc_set_ne _ _ hne]
                  exact hPresA v (fun d' hd' => hv' d' (List.mem_append_left _ hd'))
                · rcases List.mem_append.mp hmem with hInD | hEqP
                  · obtain ⟨pBox', piv', hpB', hpiv', hcb'⟩ := hDoneA buf' dim' hInD
                    have hne : buf' ≠ buf := fun heq => hBufNotDone dim' (heq ▸ hInD)
                    exact ⟨pBox', piv', hpB', hpiv', by rw [getBoxAssoc_set_ne _ _ hne]; exact hcb'⟩
                  · simp only [List.mem_singleton, Prod.mk.injEq] at hEqP
                    rcases hEqP with ⟨rfl, rfl⟩
                    exact ⟨pb, piv, hPbEqPar, hpiv, getBoxAssoc_set_self _ _ _⟩
            obtain ⟨hCB0Comp, hCB0Pres, hCB0Done⟩ := hCB0Inv
            -- 3. Certify `hFoldLF` (`(curBounds, reqFin)`)
            -- Helper: `b` tiled at `r` vs `crops.any (fun p => p.1 == b)`
            have hAnyTiled : ∀ v : Var, (sched.loopCrops r).any (fun p => p.1 == v) = true ↔ ∃ d, (v, d) ∈ sched.loopCrops r := by
              intro v; simp [List.any_eq_true, beq_iff_eq]
            let PLF (done : List FuncId) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop :=
              (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc st.1 b.sym = some box ∧
                box.length = b.dims.length ∧
                BoxSafe (OkVarAtScope spec sched san r) box ∧
                (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
              (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.2 b.sym = some box →
                b.sym ∉ spec.inputs ∧ b.constant.isNone = true ∧
                box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san r) box ∧ isBoundedBox box = true) ∧
              -- Buffers NOT produced by any `fid ∈ done` (or in `spec.outputs` or tiled at `r`) keep `curBounds0`!
              (∀ v, (v ∈ spec.outputs ∨ (∃ d, (v, d) ∈ sched.loopCrops r) ∨
                  ∀ fid ∈ done, ∀ sf, sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
                    ∀ o ∈ sf.orig.outputs, o.buffer ≠ v) →
                getBoxAssoc st.1 v = getBoxAssoc curBounds0 v) ∧
              -- Every non-input buffer in `st.1` has `BoxEvalCovers` against `parentBounds`.
              (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → ∀ parBox curBox,
                getBoxAssoc parentBounds b.sym = some parBox → getBoxAssoc st.1 b.sym = some curBox →
                ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox) ∧
              -- Every func `fid ∈ done` has its internal inputs and pad demands covered by `st.2`.
              (∀ fid ∈ done, ∀ sf, sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
                ∀ outBoxes, sf.orig.outputs.mapM (fun o => getBoxAssoc st.1 o.buffer) = some outBoxes →
                  (∀ sinp ∈ sf.inputs, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
                    inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
                    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
                    rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
                    ∃ rqBox, getBoxAssoc st.2 inBuf.sym = some rqBox ∧
                      ∀ fnEnv env, BoxEvalSub fnEnv env rawIn rqBox) ∧
                  (∀ copyOp o ob padInp padBuf,
                    sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
                    sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf →
                    padBuf.sym ∉ spec.inputs → padBuf.constant.isNone = true →
                    ∃ rqPad, getBoxAssoc st.2 padBuf.sym = some rqPad ∧
                      ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rqPad)) ∧
              -- Every func `fid ∈ done` had its untiled non-output outputs set according to `st.2`.
              (∀ fid ∈ done, ∀ sf, sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
                ∀ o ∈ sf.orig.outputs, o.buffer ∉ spec.outputs →
                  (∀ d, (o.buffer, d) ∉ sched.loopCrops r) →
                  ∀ b parBox, spec.findBuffer? o.buffer = some b →
                    getBoxAssoc parentBounds o.buffer = some parBox →
                    getBoxAssoc st.1 o.buffer = some (match getBoxAssoc st.2 o.buffer with
                      | some rqBox => boxIntersect rqBox parBox
                      | none => List.replicate b.dims.length emptyIntervalExpr)) ∧
              -- Unconsumed buffers never appear in `st.2`.
              (∀ v, (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ v) → getBoxAssoc st.2 v = none)
            have hLFInv : PLF (sched.loopFuncs r) (curBounds, reqFin) := by
              refine foldlM_except_inv (f := loopPropagateFunc spec sanFuncs r (sched.loopCrops r) parentBounds)
                (P := PLF) (sched.loopFuncs r) (curBounds0, []) (curBounds, reqFin) ?_ ?_ hFoldLF
              · refine ⟨hCB0Comp, by simp [getBoxAssoc], fun _ _ => rfl, ?_, by simp, by simp, fun _ _ => rfl⟩
                intro b hb hni parBox curBox hPar hCur fnEnv env
                by_cases hTiled : ∃ dim, (b.sym, dim) ∈ sched.loopCrops r
                · rcases hTiled with ⟨dim, hdim⟩
                  obtain ⟨pB', piv, hPB', hpiv, hCB'⟩ := hCB0Done b.sym dim hdim
                  rw [hPar, Option.some.injEq] at hPB'; subst hPB'
                  rw [hCur, Option.some.injEq] at hCB'; subst hCB'
                  obtain ⟨pB0, hPB0, _, hPbSafe, hPbBnd⟩ := hParComplete b hb
                  rw [hPar, Option.some.injEq] at hPB0; subst hPB0
                  have hPivBnd := List.all_eq_true.mp (hPbBnd hni) piv (List.mem_of_getElem? hpiv)
                  have hPivSafeT : IntervalSafe (fun _ => True) piv :=
                    ⟨fun e he => exprSafe_mono (fun _ _ => trivial) ((hPbSafe piv (List.mem_of_getElem? hpiv)).1 e he),
                     fun e he => exprSafe_mono (fun _ _ => trivial) ((hPbSafe piv (List.mem_of_getElem? hpiv)).2 e he)⟩
                  have hTileSafeT : IntervalSafe (fun _ => True) tile :=
                    ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe.1 e he),
                     fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe.2 e he)⟩
                  exact boxEvalCovers_set_intersect hpiv hPivBnd hTileBnd hPivSafeT hTileSafeT
                · push Not at hTiled
                  rw [hCB0Pres b.sym hTiled, hPar, Option.some.injEq] at hCur; subst hCur
                  exact boxEvalCovers_refl fnEnv env parBox
              · intro done fid rem ⟨cb0, rq0⟩ ⟨cb2, rq2⟩ hSplit
                  ⟨hComp0, hRq0, hPres0, hCov0, hDoneIn0, hDoneOut0, hUncon0⟩ hStep
                have hFidInLF : fid ∈ sched.loopFuncs r := by rw [hSplit]; simp
                have hFidNotInDone : fid ∉ done := by
                  have hnd := hLFNodup; rw [hSplit, List.nodup_append] at hnd
                  exact fun hm => hnd.2.2 fid hm fid List.mem_cons_self rfl
                unfold loopPropagateFunc at hStep
                simp only [bind, Except.bind] at hStep
                cases hFindSf : sanFuncs.find? (fun x => x.orig.id == fid) with
                | none => simp [hFindSf] at hStep
                | some sf =>
                  simp only [hFindSf] at hStep
                  have hsfMem := List.mem_of_find?_eq_some hFindSf
                  have hpSf := List.find?_some hFindSf
                  have hsfId : sf.orig.id = fid := beq_iff_eq.mp hpSf
                  have hfMem := hsfr.mem_spec sf hsfMem
                  have hSfAnc : spec.loops.Ancestor r (sched.computeAt sf.orig.id) := by
                    rw [hLFEq, List.mem_filter] at hFidInLF
                    exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mp (hsfId ▸ hFidInLF.2)
                  split at hStep
                  · simp at hStep
                  · rename_i cb1 hOutFold
                    split at hStep
                    · simp at hStep
                    · rename_i outBoxes hOutBoxes
                      split at hStep
                      · simp at hStep
                      · rename_i rq1 hInFold
                        · -- Disjointness helpers (same structure as `computeRootBounds_props`)
                          have hSfOutsNodup : (sf.orig.outputs.map (·.buffer)).Nodup := by
                            have hnd := hv.all_out_bufs_nodup
                            obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hfMem
                            have hSplitF : spec.funcs = spec.funcs.take k ++ sf.orig :: spec.funcs.drop (k + 1) := by
                              conv_lhs => rw [← List.take_append_drop k spec.funcs]
                              rw [List.drop_eq_getElem_cons hk, hgk]
                            rw [hSplitF, List.flatMap_append, List.flatMap_cons] at hnd
                            exact (List.nodup_append.mp (List.nodup_append.mp hnd).2.1).1
                          have hOutDisjDone : ∀ o ∈ sf.orig.outputs, ∀ fid' ∈ done, ∀ sf',
                              sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
                              ∀ o' ∈ sf'.orig.outputs, o'.buffer ≠ o.buffer := by
                            intro o ho fid' hfid' sf' hfsf' o' ho' heq
                            have hsf'Mem := List.mem_of_find?_eq_some hfsf'
                            have hpSf' := List.find?_some hfsf'
                            have hsf'Id : sf'.orig.id = fid' := beq_iff_eq.mp hpSf'
                            have hf'Eq : sf'.orig = sf.orig := Option.some.inj
                              (((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hsfr.mem_spec sf' hsf'Mem, o', ho', heq⟩).symm.trans
                                ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩))
                            have : fid' = fid := by rw [← hsf'Id, hf'Eq, hsfId]
                            exact hFidNotInDone (this ▸ hfid')
                          have hInputNotDoneOrSelf : ∀ sinp ∈ sf.inputs, ∀ fid' ∈ done ++ [fid], ∀ sf',
                              sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
                              ∀ o' ∈ sf'.orig.outputs, o'.buffer ≠ sinp.orig.buffer := by
                            intro sinp hsinp fid' hfid' sf' hfsf' o' ho' heq
                            have hsf'Mem := List.mem_of_find?_eq_some hfsf'
                            have hpSf' := List.find?_some hfsf'
                            have hsf'Id : sf'.orig.id = fid' := beq_iff_eq.mp hpSf'
                            have hf'Mem := hsfr.mem_spec sf' hsf'Mem
                            have hOrigIn := (sanFunc_input_safe hsfr hsfMem hsinp).1
                            have hProd : spec.findProducer? sinp.orig.buffer = some sf'.orig :=
                              (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf'Mem, o', ho', heq⟩
                            obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep sf'.orig hf'Mem sf.orig hfMem ⟨sinp.orig, hOrigIn, hProd⟩
                            rw [hsfId] at hi2; rw [hsf'Id] at hi1
                            have hFid'InLF : fid' ∈ sched.loopFuncs r := by
                              rw [hSplit]; rcases List.mem_append.mp hfid' with hd | h1
                              · exact List.mem_append_left _ hd
                              · simp at h1; subst h1; exact List.mem_append_right _ List.mem_cons_self
                            have hpa : spec.loops.isAncestor r (sched.computeAt fid) = true := by
                              rw [hLFEq, List.mem_filter] at hFidInLF; exact hFidInLF.2
                            have hpb : spec.loops.isAncestor r (sched.computeAt fid') = true := by
                              rw [hLFEq, List.mem_filter] at hFid'InLF; exact hFid'InLF.2
                            obtain ⟨j2, j1, hj2, hj1, hjlt⟩ := idxOf?_filter_lt
                              (p := fun x => spec.loops.isAncestor r (sched.computeAt x)) hv.order_nodup hi2 hi1 hlt hpa hpb
                            rw [← hLFEq] at hj2 hj1
                            have hj2Eq : j2 = done.length := by
                              have hget : (sched.loopFuncs r)[done.length]? = some fid := by rw [hSplit]; simp
                              have := idxOf?_eq_some_of_nodup hLFNodup hget
                              rw [hj2] at this; exact Option.some.inj this
                            have hj1Le : j1 ≤ done.length := by
                              rcases List.mem_append.mp hfid' with hInD | hEqF
                              · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hInD
                                have hget : (sched.loopFuncs r)[k]? = some fid' := by
                                  rw [hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk]
                                have := idxOf?_eq_some_of_nodup hLFNodup hget
                                rw [hj1] at this; have := Option.some.inj this; omega
                              · simp only [List.mem_singleton] at hEqF; subst hEqF
                                rw [hj2] at hj1; have := Option.some.inj hj1; omega
                            omega
                          -- Step A: certify `hOutFold`
                          let POutL (doneO : List FuncOutput) (cb : List (Var × BoxExpr)) : Prop :=
                            (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc cb b.sym = some box ∧
                              box.length = b.dims.length ∧
                              BoxSafe (OkVarAtScope spec sched san r) box ∧
                              (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
                            (∀ v, (v ∈ spec.outputs ∨ (∃ d, (v, d) ∈ sched.loopCrops r) ∨
                                ∀ o ∈ doneO, o.buffer ≠ v) → getBoxAssoc cb v = getBoxAssoc cb0 v) ∧
                            (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → ∀ parBox curBox,
                              getBoxAssoc parentBounds b.sym = some parBox → getBoxAssoc cb b.sym = some curBox →
                              ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox) ∧
                            (∀ o ∈ doneO, o.buffer ∉ spec.outputs → (∀ d, (o.buffer, d) ∉ sched.loopCrops r) →
                              ∀ b parBox, spec.findBuffer? o.buffer = some b →
                                getBoxAssoc parentBounds o.buffer = some parBox →
                                getBoxAssoc cb o.buffer = some (match getBoxAssoc rq0 o.buffer with
                                  | some rqBox => boxIntersect rqBox parBox
                                  | none => List.replicate b.dims.length emptyIntervalExpr))
                          have hCb1Inv : POutL sf.orig.outputs cb1 := by
                            refine foldlM_except_inv (P := POutL) sf.orig.outputs cb0 cb1 ?_ ?_ hOutFold
                            · exact ⟨hComp0, fun _ _ => rfl, hCov0, by simp⟩
                            · intro doneO o remO cbA cbB hSplitO ⟨hCA, hPA, hCovA, hDA⟩ hStepO
                              by_cases hSkip : (decide (o.buffer ∈ spec.outputs) || (sched.loopCrops r).any (fun p => p.1 == o.buffer)) = true
                              · simp only [hSkip, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO
                                refine ⟨hCA, fun v hv' => hPA v (by
                                    rcases hv' with h1 | h2 | h3
                                    · exact Or.inl h1
                                    · exact Or.inr (Or.inl h2)
                                    · exact Or.inr (Or.inr fun x hx => h3 x (List.mem_append_left _ hx))),
                                  hCovA, fun x hx hno hnt b parBox hfbx hpb => ?_⟩
                                rcases List.mem_append.mp hx with hxd | hx1
                                · exact hDA x hxd hno hnt b parBox hfbx hpb
                                · simp only [List.mem_singleton] at hx1; subst hx1
                                  simp only [Bool.or_eq_true, decide_eq_true_eq] at hSkip
                                  rcases hSkip with h1 | h2
                                  · exact absurd h1 hno
                                  · obtain ⟨d, hd⟩ := (hAnyTiled x.buffer).mp h2
                                    exact absurd hd (hnt d)
                              · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hStepO
                                have hoNotOut : o.buffer ∉ spec.outputs := by
                                  intro hm; simp [hm] at hSkip
                                have hoNotTiled : ∀ d, (o.buffer, d) ∉ sched.loopCrops r := by
                                  intro d hd; have h1 := (hAnyTiled o.buffer).mpr ⟨d, hd⟩; simp [h1] at hSkip
                                cases hfb : spec.findBuffer? o.buffer with | none => simp [hfb] at hStepO | some bExpr =>
                                simp only [hfb] at hStepO
                                cases hpb : getBoxAssoc parentBounds o.buffer with | none => simp [hpb] at hStepO | some pb =>
                                simp only [hpb] at hStepO
                                set reqB := match getBoxAssoc rq0 o.buffer with
                                  | some rb => boxIntersect rb pb
                                  | none => List.replicate bExpr.dims.length emptyIntervalExpr
                                by_cases hBad : (reqB.length != bExpr.dims.length || !isBoundedBox reqB) = true
                                · simp [hBad] at hStepO
                                · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO
                                  have hbExprMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                                  have hReqLen : reqB.length = bExpr.dims.length := by
                                    cases h0 : (reqB.length != bExpr.dims.length) with
                                    | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
                                  have hReqBnd : isBoundedBox reqB = true := by
                                    cases h0 : isBoundedBox reqB with | true => rfl | false => simp [h0] at hBad
                                  obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hParComplete bExpr hbExprMem.1
                                  have hpbB : getBoxAssoc parentBounds bExpr.sym = some pb := hbExprMem.2 ▸ hpb
                                  rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
                                  have hPbSafeR : BoxSafe (OkVarAtScope spec sched san r) pb := fun iv hiv =>
                                    let ⟨a, c⟩ := hPbSafe iv hiv
                                    ⟨fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (a e he),
                                     fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (c e he)⟩
                                  have hNotInB : bExpr.sym ∉ spec.inputs := fun hi => by
                                    obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid bExpr.sym hi
                                    have hoMem : o ∈ sf.orig.outputs := by rw [hSplitO]; simp
                                    exact hNoP sf.orig hfMem o hoMem hbExprMem.2.symm
                                  have hReqSafe : BoxSafe (OkVarAtScope spec sched san r) reqB := by
                                    cases hrq : getBoxAssoc rq0 o.buffer with
                                    | none => simp [reqB, hrq]; exact boxSafe_replicate_empty _
                                    | some rb =>
                                      simp only [reqB, hrq]
                                      exact boxIntersect_safe (hRq0 bExpr hbExprMem.1 rb (hbExprMem.2 ▸ hrq)).2.2.2.1 hPbSafeR
                                  have hReqCov : ∀ fnEnv env, BoxEvalCovers fnEnv env reqB pb := by
                                    intro fnEnv env
                                    cases hrq : getBoxAssoc rq0 o.buffer with
                                    | none =>
                                      simp only [reqB, hrq, ← hPbLen]
                                      exact boxEvalCovers_emptyReplicate
                                    | some rb =>
                                      simp only [reqB, hrq]
                                      obtain ⟨_, _, hRbLen, hRbSafe, hRbBnd⟩ := hRq0 bExpr hbExprMem.1 rb (hbExprMem.2 ▸ hrq)
                                      intro eCur ePar hCur hPar c hc
                                      obtain ⟨_, vb, _, hvb, hIff⟩ := evalPureBox_boxIntersect_inv
                                        (hRbLen.trans hPbLen.symm) hRbBnd (hPbBnd hNotInB)
                                        (boxSafe_true_of_okVar hRbSafe) (boxSafe_true_of_okVar hPbSafeR) hCur
                                      rw [hPar, Except.ok.injEq] at hvb; subst hvb
                                      exact ((hIff c).mp hc).2
                                  have hoNotInDoneO : ∀ x ∈ doneO, x.buffer ≠ o.buffer := by
                                    intro x hx heq
                                    have hnd := hSfOutsNodup
                                    rw [hSplitO, List.map_append, List.map_cons, List.nodup_append] at hnd
                                    exact hnd.2.2 o.buffer (List.mem_map.mpr ⟨x, hx, heq⟩) o.buffer List.mem_cons_self rfl
                                  refine ⟨fun b hb => ?_, fun v hv' => ?_, fun b hb hni parBox curBox hPar hCur fnEnv env => ?_,
                                    fun x hx hno hnt b parBox hfbx hpar => ?_⟩
                                  · by_cases hbs : b.sym = o.buffer
                                    · have hbEq : b = bExpr := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                                        ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbExprMem.1, hbExprMem.2.trans hbs.symm⟩))
                                      subst hbEq
                                      exact ⟨reqB, by rw [hbs, getBoxAssoc_set_self], hReqLen, hReqSafe, fun _ => hReqBnd⟩
                                    · rw [getBoxAssoc_set_ne _ _ hbs]; exact hCA b hb
                                  · have hne : v ≠ o.buffer := by
                                      rcases hv' with h1 | ⟨d, hd⟩ | h3
                                      · exact fun heq => hoNotOut (heq ▸ h1)
                                      · exact fun heq => hoNotTiled d (heq ▸ hd)
                                      · exact Ne.symm (h3 o (List.mem_append_right _ List.mem_cons_self))
                                    rw [getBoxAssoc_set_ne _ _ hne]
                                    exact hPA v (by
                                      rcases hv' with h1 | h2 | h3
                                      · exact Or.inl h1
                                      · exact Or.inr (Or.inl h2)
                                      · exact Or.inr (Or.inr fun x hx => h3 x (List.mem_append_left _ hx)))
                                  · by_cases hbs : b.sym = o.buffer
                                    · rw [hbs, getBoxAssoc_set_self, Option.some.injEq] at hCur; subst hCur
                                      rw [hbs, hpb, Option.some.injEq] at hPar; subst hPar
                                      exact hReqCov fnEnv env
                                    · rw [getBoxAssoc_set_ne _ _ hbs] at hCur
                                      exact hCovA b hb hni parBox curBox hPar hCur fnEnv env
                                  · rcases List.mem_append.mp hx with hxd | hx1
                                    · rw [getBoxAssoc_set_ne _ _ (hoNotInDoneO x hxd)]
                                      exact hDA x hxd hno hnt b parBox hfbx hpar
                                    · simp only [List.mem_singleton] at hx1; subst hx1
                                      rw [hfb, Option.some.injEq] at hfbx; subst b
                                      rw [hpb, Option.some.injEq] at hpar; subst hpar
                                      rw [getBoxAssoc_set_self]
                          obtain ⟨hCb1Comp, hCb1Pres, hCb1Cov, hCb1Done⟩ := hCb1Inv
                          have hCb1PresDoneOut : ∀ fid' ∈ done, ∀ sf',
                              sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
                              ∀ o' ∈ sf'.orig.outputs, getBoxAssoc cb1 o'.buffer = getBoxAssoc cb0 o'.buffer := by
                            intro fid' hfid' sf' hfsf' o' ho'
                            exact hCb1Pres o'.buffer (Or.inr (Or.inr fun o ho => Ne.symm (hOutDisjDone o ho fid' hfid' sf' hfsf' o' ho')))
                          have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc cb1 o.buffer) = some outBoxes :=
                            mapM_option_of_except (fun o ob ho => by
                              cases h0 : getBoxAssoc cb1 o.buffer with
                              | none => simp [h0] at ho
                              | some b => simp only [h0, Except.ok.injEq] at ho; subst ho; rfl) hOutBoxes
                          have hOutBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec sched san r) ob := by
                            intro ob hob
                            obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hob
                            obtain ⟨hLenOB, hMapOB⟩ := mapM_option_getElem hOutBoxesOpt
                            have hkO : k < sf.orig.outputs.length := by omega
                            obtain ⟨ob', hob', hget⟩ := hMapOB k sf.orig.outputs[k] (List.getElem?_eq_getElem hkO)
                            rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hob'; subst hob'
                            obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hkO)
                            have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                            obtain ⟨bx, hbx, _, hSf, _⟩ := hCb1Comp b hbMem.1
                            have hgetB : getBoxAssoc cb1 b.sym = some ob := hbMem.2 ▸ hget
                            rw [hgetB, Option.some.injEq] at hbx; subst hbx; exact hSf
                          -- Helper: `unionBoxAssoc` preserves `hRq` safety and `BoxEvalSub`
                          have hUnionPresL : ∀ (rqA : List (Var × BoxExpr)) (inBuf : BufferExpr) (addBox : BoxExpr),
                              inBuf ∈ spec.buffers → inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
                              (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rqA b.sym = some box →
                                b.sym ∉ spec.inputs ∧ b.constant.isNone = true ∧
                                box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san r) box ∧ isBoundedBox box = true) →
                              addBox.length = inBuf.dims.length →
                              BoxSafe (OkVarAtScope spec sched san r) addBox →
                              isBoundedBox addBox = true →
                              (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) b.sym = some box →
                                b.sym ∉ spec.inputs ∧ b.constant.isNone = true ∧
                                box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san r) box ∧ isBoundedBox box = true) ∧
                              (∀ b ∈ spec.buffers, ∀ prevBox, getBoxAssoc rqA b.sym = some prevBox →
                                ∃ newBox, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) b.sym = some newBox ∧
                                  ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox) ∧
                              (∃ newBox, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) inBuf.sym = some newBox ∧
                                ∀ fnEnv env, BoxEvalSub fnEnv env addBox newBox) := by
                            intro rqA inBuf addBox hInBufMem hni hnc hSafeA hAddLen hAddSafe hAddBnd
                            refine ⟨?_, ?_, ?_⟩
                            · intro b hb bx hget
                              by_cases hbs : b.sym = inBuf.sym
                              · have hbEq : b = inBuf := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                                  ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, hbs.symm⟩))
                                subst hbEq
                                rw [getBoxAssoc_union_self] at hget
                                cases hprev : getBoxAssoc rqA b.sym with
                                | none => simp only [hprev, Option.some.injEq] at hget; subst hget; exact ⟨hni, hnc, hAddLen, hAddSafe, hAddBnd⟩
                                | some prev =>
                                  simp only [hprev, Option.some.injEq] at hget; subst hget
                                  obtain ⟨_, _, hPLen, hPSafe, hPBnd⟩ := hSafeA b hb prev hprev
                                  exact ⟨hni, hnc, by rw [boxUnion_length, hPLen, hAddLen, Nat.max_self],
                                    boxUnion_safe hPSafe hAddSafe, isBoundedBox_boxUnion hPBnd hAddBnd⟩
                              · rw [getBoxAssoc_union_ne _ _ hbs] at hget; exact hSafeA b hb bx hget
                            · intro b hb prevBox hprev
                              by_cases hbs : b.sym = inBuf.sym
                              · have hbEq : b = inBuf := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                                  ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, hbs.symm⟩))
                                subst hbEq
                                obtain ⟨_, _, hPLen, hPSafe, hPBnd⟩ := hSafeA b hb prevBox hprev
                                refine ⟨boxUnion prevBox addBox, by rw [getBoxAssoc_union_self, hprev], fun fnEnv env eU hU => ?_⟩
                                obtain ⟨va, _, hva, _, hLeft, _⟩ := evalPureBox_boxUnion_inv (hPLen.trans hAddLen.symm)
                                  hPBnd hAddBnd (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hU
                                exact ⟨va, hva, hLeft⟩
                              · exact ⟨prevBox, by rw [getBoxAssoc_union_ne _ _ hbs]; exact hprev,
                                  fun fnEnv env => boxEvalSub_refl fnEnv env prevBox⟩
                            · rw [getBoxAssoc_union_self]
                              cases hprev : getBoxAssoc rqA inBuf.sym with
                              | none => exact ⟨addBox, rfl, fun fnEnv env => boxEvalSub_refl fnEnv env addBox⟩
                              | some prev =>
                                obtain ⟨_, _, hPLen, hPSafe, hPBnd⟩ := hSafeA inBuf hInBufMem prev hprev
                                refine ⟨boxUnion prev addBox, rfl, fun fnEnv env eU hU => ?_⟩
                                obtain ⟨_, vb, _, hvb, _, hRight⟩ := evalPureBox_boxUnion_inv (hPLen.trans hAddLen.symm)
                                  hPBnd hAddBnd (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hU
                                exact ⟨vb, hvb, hRight⟩
                          -- Step B: certify `hInFold`
                          let PInL (doneI : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
                            (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq b.sym = some box →
                              b.sym ∉ spec.inputs ∧ b.constant.isNone = true ∧
                              box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san r) box ∧ isBoundedBox box = true) ∧
                            (∀ v, (∀ sinp ∈ doneI, sinp.orig.buffer ≠ v) → getBoxAssoc rq v = getBoxAssoc rq0 v) ∧
                            (∀ b ∈ spec.buffers, ∀ prevBox, getBoxAssoc rq0 b.sym = some prevBox →
                              ∃ newBox, getBoxAssoc rq b.sym = some newBox ∧
                                ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox) ∧
                            (∀ sinp ∈ doneI, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
                              inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
                              let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
                              rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
                              ∃ rqBox, getBoxAssoc rq inBuf.sym = some rqBox ∧
                                ∀ fnEnv env, BoxEvalSub fnEnv env rawIn rqBox)
                          have hRq1Inv : PInL sf.inputs rq1 := by
                            refine foldlM_except_inv (P := PInL) sf.inputs rq0 rq1 ?_ ?_ hInFold
                            · exact ⟨hRq0, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩, by simp⟩
                            · intro doneI sinp remI rqA rqB hSplitI ⟨hSafeA, hPresA, hMonoA, hDoneIA⟩ hStepI
                              have hsinpMem : sinp ∈ sf.inputs := by rw [hSplitI]; simp
                              cases hfb : spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hStepI | some inBuf =>
                              simp only [hfb] at hStepI
                              have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                              by_cases hInt : (!(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone) = true
                              · simp only [hInt, ↓reduceIte] at hStepI
                                have hni : inBuf.sym ∉ spec.inputs := by
                                  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hInt; exact hInt.1
                                have hnc : inBuf.constant.isNone = true := (Bool.and_eq_true .. |>.mp hInt).2
                                set rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
                                by_cases hBad : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true
                                · simp [hBad] at hStepI
                                · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepI; subst hStepI
                                  have hRawLen : rawIn.length = inBuf.dims.length := by
                                    cases h0 : (rawIn.length != inBuf.dims.length) with
                                    | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
                                  have hRawBnd : isBoundedBox rawIn = true := by
                                    cases h0 : isBoundedBox rawIn with | true => rfl | false => simp [h0] at hBad
                                  have hRawSafe : BoxSafe (OkVarAtScope spec sched san r) rawIn :=
                                    computeInputBounds_safe_at_scope hv hsfr hrLt hsfMem hsinpMem hOutBoxesSafe
                                  obtain ⟨hSafeB, hMonoStep, hNewRaw⟩ :=
                                    hUnionPresL rqA inBuf rawIn hInBufMem.1 hni hnc hSafeA hRawLen hRawSafe hRawBnd
                                  refine ⟨hSafeB, ?_, ?_, ?_⟩
                                  · intro v hv'
                                    have hne : v ≠ inBuf.sym := hInBufMem.2 ▸ Ne.symm (hv' sinp (List.mem_append_right _ List.mem_cons_self))
                                    rw [getBoxAssoc_union_ne _ _ hne]
                                    exact hPresA v (fun x hx => hv' x (List.mem_append_left _ hx))
                                  · intro b hb pb hpb
                                    obtain ⟨midB, hmid, hSub1⟩ := hMonoA b hb pb hpb
                                    obtain ⟨newB, hnew, hSub2⟩ := hMonoStep b hb midB hmid
                                    exact ⟨newB, hnew, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                                  · intro x hx inB hinB hniX hncX
                                    rcases List.mem_append.mp hx with hxd | hx1
                                    · obtain ⟨hl, hb, midB, hmid, hSub1⟩ := hDoneIA x hxd inB hinB hniX hncX
                                      have hinBMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinB
                                      obtain ⟨newB, hnew, hSub2⟩ := hMonoStep inB hinBMem.1 midB hmid
                                      exact ⟨hl, hb, newB, hnew, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                                    · simp only [List.mem_singleton] at hx1; subst hx1
                                      rw [hfb] at hinB; simp only [Option.some.injEq] at hinB; subst hinB
                                      obtain ⟨newB, hnew, hSub⟩ := hNewRaw
                                      exact ⟨hRawLen, hRawBnd, newB, hnew, hSub⟩
                              · simp only [hInt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepI; subst hStepI
                                have hNotInt : ¬ (inBuf.sym ∉ spec.inputs ∧ inBuf.constant.isNone = true) := by
                                  rintro ⟨hni, hnc⟩; simp [hni, hnc] at hInt
                                refine ⟨hSafeA, fun v hv' => hPresA v (fun x hx => hv' x (List.mem_append_left _ hx)),
                                  hMonoA, fun x hx inB hinB hniX hncX => ?_⟩
                                rcases List.mem_append.mp hx with hxd | hx1
                                · exact hDoneIA x hxd inB hinB hniX hncX
                                · simp only [List.mem_singleton] at hx1; subst hx1
                                  rw [hfb] at hinB; simp only [Option.some.injEq] at hinB; subst hinB
                                  exact absurd ⟨hniX, hncX⟩ hNotInt
                          obtain ⟨hRq1Safe, hRq1Pres, hRq1Mono, hRq1Done⟩ := hRq1Inv
                          -- Step C: padded copy step in `hStep`
                          have hPadLiftL :
                              cb2 = cb1 ∧
                              (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq2 b.sym = some box →
                                b.sym ∉ spec.inputs ∧ b.constant.isNone = true ∧
                                box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san r) box ∧ isBoundedBox box = true) ∧
                              (∀ v, (∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v) → getBoxAssoc rq2 v = getBoxAssoc rq1 v) ∧
                              (∀ b ∈ spec.buffers, ∀ prevBox, getBoxAssoc rq1 b.sym = some prevBox →
                                ∃ newBox, getBoxAssoc rq2 b.sym = some newBox ∧
                                  ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox) ∧
                              (∀ copyOp o ob padInp padBuf,
                                sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
                                sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf →
                                padBuf.sym ∉ spec.inputs → padBuf.constant.isNone = true →
                                ∃ rqPad, getBoxAssoc rq2 padBuf.sym = some rqPad ∧
                                  ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rqPad) := by
                            cases hk : sf.orig.kind with
                            | call _ _ _ =>
                              simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                              exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                fun _ _ _ _ _ hck => by simp at hck⟩
                            | copy copyOp isPadded =>
                              cases isPadded with
                              | false =>
                                simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                  fun _ _ _ _ _ hck => by simp at hck⟩
                              | true =>
                                cases hsi : sf.inputs with
                                | nil =>
                                  simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                  exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                    fun _ _ _ _ _ _ _ _ hget => by simp at hget⟩
                                | cons s0 r0 =>
                                  cases r0 with
                                  | nil =>
                                    simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                    exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                      fun _ _ _ _ _ _ _ _ hget => by simp at hget⟩
                                  | cons padInp r1 =>
                                    cases r1 with
                                    | cons _ _ =>
                                      simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                      exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                        fun _ _ _ _ _ _ _ _ _ _ _ _ => by
                                          have ⟨_, _, hPadS, _⟩ := hv.copy_struct sf.orig hfMem copyOp true hk
                                          obtain ⟨_, _, _, _, _, hInLen, _⟩ := hPadS rfl
                                          have hlen := hsfr.inputs_len sf hsfMem
                                          rw [hsi, hInLen] at hlen; simp at hlen⟩
                                    | nil =>
                                      cases hobL : outBoxes with
                                      | nil =>
                                        simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                        exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                          fun _ _ _ _ _ _ _ h => by simp at h⟩
                                      | cons ob rOB =>
                                        cases rOB with
                                        | cons _ _ =>
                                          simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                                          exact ⟨rfl, hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                            fun _ _ _ _ _ _ _ h => by simp at h⟩
                                        | nil =>
                                          simp only [hk, hsi, hobL] at hStep
                                          cases hfbP : spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hStep | some padBuf =>
                                          simp only [hfbP] at hStep
                                          have hPadBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                                          by_cases hIntP : (!(padBuf.sym ∈ spec.inputs) && padBuf.constant.isNone) = true
                                          · simp only [hIntP, ↓reduceIte] at hStep
                                            have hniP : padBuf.sym ∉ spec.inputs := by
                                              simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hIntP; exact hIntP.1
                                            have hncP : padBuf.constant.isNone = true := (Bool.and_eq_true .. |>.mp hIntP).2
                                            set padDemand := ob.take padBuf.dims.length
                                            by_cases hBadP : (padDemand.length != padBuf.dims.length || !isBoundedBox padDemand) = true
                                            · simp [hBadP] at hStep
                                            · simp only [hBadP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStep
                                              rcases hStep with ⟨rfl, rfl⟩
                                              have hPadLen : padDemand.length = padBuf.dims.length := by
                                                cases h0 : (padDemand.length != padBuf.dims.length) with
                                                | true => simp [h0] at hBadP | false => exact bne_eq_false_iff_eq.mp h0
                                              have hPadBnd : isBoundedBox padDemand = true := by
                                                cases h0 : isBoundedBox padDemand with | true => rfl | false => simp [h0] at hBadP
                                              have hPadSafe : BoxSafe (OkVarAtScope spec sched san r) padDemand :=
                                                boxSafe_take (hOutBoxesSafe ob (by rw [hobL]; exact List.mem_cons_self)) _
                                              obtain ⟨hSafe2, hMono2, hNew2⟩ :=
                                                hUnionPresL rq1 padBuf padDemand hPadBufMem.1 hniP hncP hRq1Safe hPadLen hPadSafe hPadBnd
                                              refine ⟨rfl, hSafe2, ?_, hMono2, ?_⟩
                                              · intro v hv'
                                                have hne : v ≠ padBuf.sym := by rw [hPadBufMem.2]; exact Ne.symm (hv' padInp (by simp))
                                                exact getBoxAssoc_union_ne _ _ hne
                                              · intro _ _ ob' padInp' padBuf' _ _ hob' hgetP hfbP' _ _
                                                simp only [List.cons.injEq, and_true] at hob'; subst hob'
                                                simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP
                                                subst hgetP; rw [hfbP] at hfbP'; simp only [Option.some.injEq] at hfbP'; subst hfbP'
                                                exact hNew2
                                          · simp only [hIntP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStep
                                            rcases hStep with ⟨rfl, rfl⟩
                                            refine ⟨rfl, hRq1Safe, fun _ _ => rfl,
                                              fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩,
                                              fun _ _ _ padInp' padBuf' _ _ _ hgetP hfbP' hniP' hncP' => ?_⟩
                                            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP
                                            subst hgetP; rw [hfbP] at hfbP'; simp only [Option.some.injEq] at hfbP'; subst hfbP'
                                            simp [hniP', hncP'] at hIntP
                          obtain ⟨rfl, hPadSafe, hPadPres, hPadMono, hPadNew⟩ := hPadLiftL
                          -- Assemble `PLF (done ++ [fid]) (cb2, rq2)`
                          refine ⟨hCb1Comp, hPadSafe, ?_, hCb1Cov, ?_, ?_, ?_⟩
                          · intro v hv'
                            have hPresStep : getBoxAssoc cb2 v = getBoxAssoc cb0 v := by
                              apply hCb1Pres v
                              rcases hv' with h1 | h2 | h3
                              · exact Or.inl h1
                              · exact Or.inr (Or.inl h2)
                              · exact Or.inr (Or.inr fun o ho => h3 fid (List.mem_append_right _ List.mem_cons_self) sf hFindSf o ho)
                            rw [hPresStep]
                            apply hPres0 v
                            rcases hv' with h1 | h2 | h3
                            · exact Or.inl h1
                            · exact Or.inr (Or.inl h2)
                            · exact Or.inr (Or.inr fun fid' hfid' => h3 fid' (List.mem_append_left _ hfid'))
                          · intro fid' hfid' sf' hfsf' obs hobs
                            rcases List.mem_append.mp hfid' with hInDone | hEqFid
                            · have hMapEq : sf'.orig.outputs.mapM (fun o => getBoxAssoc cb2 o.buffer) =
                                  sf'.orig.outputs.mapM (fun o => getBoxAssoc cb0 o.buffer) :=
                                mapM_option_congr (fun o ho => hCb1PresDoneOut fid' hInDone sf' hfsf' o ho)
                              rw [hMapEq] at hobs
                              obtain ⟨hInD, hPadD⟩ := hDoneIn0 fid' hInDone sf' hfsf' obs hobs
                              refine ⟨fun sinp hsinp inBuf hinBuf hni hnc => ?_,
                                fun copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP => ?_⟩
                              · obtain ⟨hl, hb, rq0B, hrq0B, hSub0⟩ := hInD sinp hsinp inBuf hinBuf hni hnc
                                have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinBuf
                                obtain ⟨rq1B, hrq1B, hSub1⟩ := hRq1Mono inBuf hInMem.1 rq0B hrq0B
                                obtain ⟨rq2B, hrq2B, hSub2⟩ := hPadMono inBuf hInMem.1 rq1B hrq1B
                                exact ⟨hl, hb, rq2B, hrq2B, fun fnEnv env =>
                                  boxEvalSub_trans (hSub0 fnEnv env) (boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env))⟩
                              · obtain ⟨rq0P, hrq0P, hSub0⟩ := hPadD copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP
                                have hPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                                obtain ⟨rq1P, hrq1P, hSub1⟩ := hRq1Mono padBuf hPMem.1 rq0P hrq0P
                                obtain ⟨rq2P, hrq2P, hSub2⟩ := hPadMono padBuf hPMem.1 rq1P hrq1P
                                exact ⟨rq2P, hrq2P, fun fnEnv env =>
                                  boxEvalSub_trans (hSub0 fnEnv env) (boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env))⟩
                            · simp only [List.mem_singleton] at hEqFid; subst hEqFid
                              rw [hFindSf] at hfsf'; simp only [Option.some.injEq] at hfsf'; subst hfsf'
                              rw [hOutBoxesOpt, Option.some.injEq] at hobs; subst hobs
                              refine ⟨fun sinp hsinp inBuf hinBuf hni hnc => ?_, hPadNew⟩
                              obtain ⟨hl, hb, rq1B, hrq1B, hSub1⟩ := hRq1Done sinp hsinp inBuf hinBuf hni hnc
                              have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinBuf
                              obtain ⟨rq2B, hrq2B, hSub2⟩ := hPadMono inBuf hInMem.1 rq1B hrq1B
                              exact ⟨hl, hb, rq2B, hrq2B, fun fnEnv env => boxEvalSub_trans (hSub1 fnEnv env) (hSub2 fnEnv env)⟩
                          · intro fid' hfid' sf' hfsf' o' ho' hno hnt b' parBox hfb' hpar
                            have hPresRq : getBoxAssoc rq2 o'.buffer = getBoxAssoc rq0 o'.buffer := by
                              have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ o'.buffer :=
                                fun sinp hsinp heq => hInputNotDoneOrSelf sinp hsinp fid' hfid' sf' hfsf' o' ho' heq.symm
                              rw [hPadPres o'.buffer hNoIn, hRq1Pres o'.buffer hNoIn]
                            rw [hPresRq]
                            rcases List.mem_append.mp hfid' with hInDone | hEqFid
                            · rw [hCb1PresDoneOut fid' hInDone sf' hfsf' o' ho']
                              exact hDoneOut0 fid' hInDone sf' hfsf' o' ho' hno hnt b' parBox hfb' hpar
                            · simp only [List.mem_singleton] at hEqFid; subst hEqFid
                              rw [hFindSf] at hfsf'; simp only [Option.some.injEq] at hfsf'; subst hfsf'
                              exact hCb1Done o' ho' hno hnt b' parBox hfb' hpar
                          · intro v hvUncon
                            have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v := fun sinp hsinp =>
                              hvUncon sf.orig hfMem sinp.orig (sanFunc_input_safe hsfr hsfMem hsinp).1
                            rw [hPadPres v hNoIn, hRq1Pres v hNoIn]
                            exact hUncon0 v hvUncon
            -- 4. Assemble all conclusions of `analyzeOneLoop_props`!
            obtain ⟨hFinComp, hFinRq, hFinPres, hFinCov, hFinIn, hFinOut, hFinUncon⟩ := hLFInv
            refine ⟨rfl, rfl, rfl, rfl, hLBSafe, hLBBnd, hLBCov, hFinComp, ?_⟩
            intro b hb parBox curBox hPar hCur
            refine ⟨fun hni => hFinCov b hb hni parBox curBox hPar hCur, ?_, ?_, ?_, ?_⟩
            · -- Tiled buffer
              intro dim hdim
              obtain ⟨pB', piv, hPB', hpiv, hCB'⟩ := hCB0Done b.sym dim hdim
              rw [hPar, Option.some.injEq] at hPB'; subst hPB'
              have hKeep := hFinPres b.sym (Or.inr (Or.inl ⟨dim, hdim⟩))
              rw [hKeep, hCB', Option.some.injEq] at hCur; subst hCur
              exact ⟨piv, hpiv, rfl⟩
            · -- Untiled & (external output OR producer not inside `r`)
              intro hNotTiled hCond
              have hKeep : getBoxAssoc curBounds b.sym = getBoxAssoc curBounds0 b.sym := by
                apply hFinPres b.sym
                rcases hCond with hOut | hNoProd
                · exact Or.inl hOut
                · refine Or.inr (Or.inr fun fid hfid sf hfsf o ho heq => ?_)
                  have hsfMem := List.mem_of_find?_eq_some hfsf
                  have hpSf := List.find?_some hfsf
                  have hsfId : sf.orig.id = fid := beq_iff_eq.mp hpSf
                  have hfMem := hsfr.mem_spec sf hsfMem
                  have hProd : spec.findProducer? b.sym = some sf.orig :=
                    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, heq⟩
                  rw [hLFEq, List.mem_filter] at hfid
                  have hAnc : spec.loops.Ancestor r (sched.computeAt sf.orig.id) :=
                    (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mp (hsfId ▸ hfid.2)
                  exact hNoProd sf.orig hProd hAnc
              rw [hKeep, hCB0Pres b.sym hNotTiled, hPar, Option.some.injEq] at hCur
              exact hCur.symm
            · -- Untiled internal buffer produced inside `r`
              intro hni hno hnc hNotTiled f hProd hFAnc sg hsg hsgLF outBoxes hOutBoxes
              have ⟨hfMem, oF, hoF, hoFEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
              obtain ⟨sf, hsfFind, hsfOrig⟩ := hsfr.complete f hfMem
              have hfInLF : f.id ∈ sched.loopFuncs r := by
                rw [hLFEq, List.mem_filter]
                exact ⟨hv.order_mem f hfMem,
                  (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid f hfMem).2.1).mpr hFAnc⟩
              have hsgFind := (findSanFunc?_eq_some_iff hsfr).mpr ⟨hsg, rfl⟩
              obtain ⟨hInC, hPadC⟩ := hFinIn sg.orig.id hsgLF sg hsgFind outBoxes hOutBoxes
              obtain ⟨parBox', hPar', hParLen, hParSafe, hParBnd⟩ := hParComplete b hb
              rw [hPar, Option.some.injEq] at hPar'; subst hPar'
              have hParSafeR : BoxSafe (OkVarAtScope spec sched san r) parBox := fun iv hiv =>
                let ⟨a, c⟩ := hParSafe iv hiv
                ⟨fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (a e he),
                 fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (c e he)⟩
              have hfbB : spec.findBuffer? b.sym = some b := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩
              refine ⟨fun sinp hsinp hEqSym => ?_, fun copyOp o ob padInp hk ho hob hgetP hEqSym fnEnv env eCur hEvCur => ?_⟩
              · obtain ⟨hl, hbnd, rqBox, hrqBox, hSub⟩ := hInC sinp hsinp b (hEqSym ▸ hfbB) hni hnc
                have hCurEq := hFinOut f.id hfInLF sf hsfFind oF (hsfOrig ▸ hoF) (hoFEq ▸ hno)
                  (fun d => hoFEq ▸ hNotTiled d) b parBox (hoFEq ▸ hfbB) (hoFEq ▸ hPar)
                rw [hoFEq, hrqBox, hCur, Option.some.injEq] at hCurEq; subst hCurEq
                obtain ⟨_, _, hRqLen, hRqSafe, hRqBnd⟩ := hFinRq b hb rqBox hrqBox
                refine ⟨hl, hbnd, fun fnEnv env eCur hEvCur => ?_⟩
                obtain ⟨eRq, ePar, hEvRq, hEvPar, hIff⟩ := evalPureBox_boxIntersect_inv
                  (hRqLen.trans hParLen.symm) hRqBnd (hParBnd hni)
                  (boxSafe_true_of_okVar hRqSafe) (boxSafe_true_of_okVar hParSafeR) hEvCur
                obtain ⟨eRaw, hEvRaw, hRawSub⟩ := hSub fnEnv env eRq hEvRq
                exact ⟨eRaw, ePar, hEvRaw, hEvPar, fun c hcRaw hcPar => (hIff c).mpr ⟨hRawSub c hcRaw, hcPar⟩⟩
              · obtain ⟨rqPad, hrqPad, hSub⟩ := hPadC copyOp o ob padInp b hk ho hob hgetP (hEqSym ▸ hfbB) hni hnc
                have hCurEq := hFinOut f.id hfInLF sf hsfFind oF (hsfOrig ▸ hoF) (hoFEq ▸ hno)
                  (fun d => hoFEq ▸ hNotTiled d) b parBox (hoFEq ▸ hfbB) (hoFEq ▸ hPar)
                rw [hoFEq, hrqPad, hCur, Option.some.injEq] at hCurEq; subst hCurEq
                obtain ⟨_, _, hRqLen, hRqSafe, hRqBnd⟩ := hFinRq b hb rqPad hrqPad
                obtain ⟨eRq, ePar, hEvRq, hEvPar, hIff⟩ := evalPureBox_boxIntersect_inv
                  (hRqLen.trans hParLen.symm) hRqBnd (hParBnd hni)
                  (boxSafe_true_of_okVar hRqSafe) (boxSafe_true_of_okVar hParSafeR) hEvCur
                obtain ⟨ePad, hEvPad, hPadSub⟩ := hSub fnEnv env eRq hEvRq
                exact ⟨ePad, ePar, hEvPad, hEvPar, fun c hcPad hcPar => (hIff c).mpr ⟨hPadSub c hcPad, hcPar⟩⟩
            · -- Unconsumed untiled buffer: either unchanged (`parBox`) or empty replicate!
              intro hno hNotTiled hUncon
              by_cases hProdIn : ∃ f, spec.findProducer? b.sym = some f ∧ spec.loops.Ancestor r (sched.computeAt f.id)
              · obtain ⟨f, hProd, hFAnc⟩ := hProdIn
                obtain ⟨hfMem, oF, hoF, hoFEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
                obtain ⟨sf, hsfFind, hsfOrig⟩ := hsfr.complete f hfMem
                have hfInLF : f.id ∈ sched.loopFuncs r := by
                  rw [hLFEq, List.mem_filter]
                  exact ⟨hv.order_mem f hfMem,
                    (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid f hfMem).2.1).mpr hFAnc⟩
                have hfbB : spec.findBuffer? b.sym = some b := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩
                have hCurEq := hFinOut f.id hfInLF sf hsfFind oF (hsfOrig ▸ hoF) (hoFEq ▸ hno)
                  (fun d => hoFEq ▸ hNotTiled d) b parBox (hoFEq ▸ hfbB) (hoFEq ▸ hPar)
                rw [hoFEq, hFinUncon b.sym hUncon, hCur, Option.some.injEq] at hCurEq
                exact Or.inr hCurEq
              · push Not at hProdIn
                have hKeep : getBoxAssoc curBounds b.sym = getBoxAssoc curBounds0 b.sym := by
                  apply hFinPres b.sym
                  refine Or.inr (Or.inr fun fid hfid sf hfsf o ho heq => ?_)
                  have hsfMem := List.mem_of_find?_eq_some hfsf
                  have hpSf := List.find?_some hfsf
                  have hsfId : sf.orig.id = fid := beq_iff_eq.mp hpSf
                  have hfMem := hsfr.mem_spec sf hsfMem
                  have hProd : spec.findProducer? b.sym = some sf.orig :=
                    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, heq⟩
                  rw [hLFEq, List.mem_filter] at hfid
                  have hAnc : spec.loops.Ancestor r (sched.computeAt sf.orig.id) :=
                    (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mp (hsfId ▸ hfid.2)
                  exact hProdIn sf.orig hProd hAnc
                rw [hKeep, hCB0Pres b.sym hNotTiled, hPar, Option.some.injEq] at hCur
                exact Or.inl hCur.symm
    · simp at hRun

/-- Part 1 of single-loop monotonicity: `sa.loopBounds` evaluates cleanly to a bounded integer
    interval in any parent environment where parent non-constant bounds satisfy `BoxDimSub`. -/
theorem analyzeOneLoop_loopBounds_eval {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {r : LoopRef} {step mw : Expr} {parentBounds : List (Var × BoxExpr)} {sa : ScopeAnalysis}
    {fnEnv : PureExprEnv} {parEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched)
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hParComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parentBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hParSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc parentBounds b.sym = some box → BoxDimSub fnEnv parEnv box (reqBox b.sym))
    (hRun : analyzeOneLoop spec sched sanFuncs r step mw parentBounds = .ok sa) :
    ∃ lo hi, evalPureInterval fnEnv parEnv sa.loopBounds = .ok (some lo, some hi) := by
  obtain ⟨hCropsNe, _, hCropsValid⟩ := hv.loopCrops_valid r hr1 hrLt
  unfold analyzeOneLoop at hRun
  simp only [bind, Except.bind] at hRun
  split at hRun
  · simp at hRun
  · rename_i lBounds? hFoldLB
    split at hRun
    · rename_i lb
      split at hRun
      · simp at hRun
      · split at hRun
        · simp at hRun
        · simp only [Except.ok.injEq] at hRun; subst hRun
          · let PE (done : List (Var × Nat)) (acc? : Option IntervalExpr) : Prop :=
              (done = [] → acc? = none) ∧
              (done ≠ [] → ∃ acc lo hi, acc? = some acc ∧
                IntervalSafe (fun _ => True) acc ∧
                evalPureInterval fnEnv parEnv acc = .ok (some lo, some hi))
            have hPE : PE (sched.loopCrops r) (some lb) := by
              refine foldlM_except_inv (P := PE) (sched.loopCrops r) none (some lb) ?_ ?_ hFoldLB
              · exact ⟨fun _ => rfl, fun h => absurd rfl h⟩
              · intro done p rem acc? acc?' hSplit ⟨hNil, hNe⟩ hStep
                rcases p with ⟨buf, dim⟩
                have hpMem : (buf, dim) ∈ sched.loopCrops r := by rw [hSplit]; simp
                obtain ⟨fP, b, hProd, hfb, hdLt, _, _, _⟩ := hCropsValid buf dim hpMem
                have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
                have hNotIn : b.sym ∉ spec.inputs := fun hi => by
                  obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi
                  exact hNoP fP hfP oP hoP (hoEq.trans hbMem.2.symm)
                have hNotConst : b.constant.isNone = true := by
                  cases hc : b.constant with | none => rfl | some _ =>
                  exact absurd (hoEq.trans hbMem.2.symm) ((hv.buffers_disjoint_args_lets b hbMem.1).2.2 (by simp [hc]) fP hfP oP hoP)
                cases hpb : getBoxAssoc parentBounds buf with | none => simp [hpb] at hStep | some pb =>
                simp only [hpb] at hStep
                cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
                simp only [hpiv] at hStep
                by_cases hBad : (!isBoundedInterval piv) = true
                · simp [hBad] at hStep
                · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst hStep
                  obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hParComplete b hbMem.1
                  have hpbB : getBoxAssoc parentBounds b.sym = some pb := hbMem.2 ▸ hpb
                  rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
                  have hPivSafeT : IntervalSafe (fun _ => True) piv :=
                    ⟨fun e he => exprSafe_mono (fun _ _ => trivial) ((hPbSafe piv (List.mem_of_getElem? hpiv)).1 e he),
                     fun e he => exprSafe_mono (fun _ _ => trivial) ((hPbSafe piv (List.mem_of_getElem? hpiv)).2 e he)⟩
                  have hSubPb := hParSub b hbMem.1 hNotConst pb hpbB
                  have hdLtReq : dim < (reqBox b.sym).length := by rw [← hSubPb.1, hPbLen]; exact hdLt
                  obtain ⟨pLo, pHi, hEvPiv, _⟩ :=
                    boxDimSub_bounded_eval (hPbBnd hNotIn) hSubPb dim piv (reqBox b.sym)[dim] hpiv (List.getElem?_eq_getElem hdLtReq)
                  refine ⟨fun h => by simp at h, fun _ => ?_⟩
                  cases hAcc : acc? with
                  | none => exact ⟨piv, pLo, pHi, rfl, hPivSafeT, hEvPiv⟩
                  | some acc =>
                    have hDoneNe : done ≠ [] := by intro h; rw [hNil h] at hAcc; simp at hAcc
                    obtain ⟨acc0, loA, hiA, hAcc0, hAccSafeT, hEvA⟩ := hNe hDoneNe
                    rw [hAcc, Option.some.injEq] at hAcc0; subst hAcc0
                    have hEvU := evalPureInterval_emptyAwareIntervalUnion hAccSafeT hPivSafeT hEvA hEvPiv
                    by_cases h1 : hiA < loA
                    · exact ⟨emptyAwareIntervalUnion acc piv, pLo, pHi, rfl,
                        intervalSafe_emptyAwareIntervalUnion hAccSafeT hPivSafeT,
                        by simpa [optIntervalEmptyAwareUnion, h1] using hEvU⟩
                    · by_cases h2 : pHi < pLo
                      · exact ⟨emptyAwareIntervalUnion acc piv, loA, hiA, rfl,
                          intervalSafe_emptyAwareIntervalUnion hAccSafeT hPivSafeT,
                          by simpa [optIntervalEmptyAwareUnion, h1, h2] using hEvU⟩
                      · exact ⟨emptyAwareIntervalUnion acc piv, min loA pLo, max hiA pHi, rfl,
                          intervalSafe_emptyAwareIntervalUnion hAccSafeT hPivSafeT,
                          by simpa [optIntervalEmptyAwareUnion, h1, h2] using hEvU⟩
            obtain ⟨_, hNe⟩ := hPE
            obtain ⟨lb0, lo, hi, hEq, _, hEv⟩ := hNe hCropsNe
            simp only [Option.some.injEq] at hEq; subst hEq
            exact ⟨lo, hi, hEv⟩
    · simp at hRun

/-- Part 2 of single-loop monotonicity: inside loop `r`, every non-constant buffer's loop bounds
    satisfy `BoxDimSub fnEnv curEnv box (reqBox b.sym)`. -/
theorem analyzeOneLoop_bounds_mono {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {r : LoopRef} {step mw : Expr} {parentBounds : List (Var × BoxExpr)} {sa : ScopeAnalysis}
    {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hEv : SanFuncsEvalEq fnEnv san rootEnv sanEnv sanFuncs)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope spec sched san 0 v → curEnv v = sanEnv v)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hStepSafe : ExprSafe (OkVarAtScope spec sched san 0) step)
    (hStepEval : ∃ sVal : Int, evalPureInt fnEnv sanEnv step = .ok sVal)
    (hLvBound : ∃ lvVal : Int, curEnv (sched.loopVar r) = some (.int lvVal))
    (hParComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parentBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hParSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc parentBounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym))
    (hRun : analyzeOneLoop spec sched sanFuncs r step mw parentBounds = .ok sa) :
    ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc sa.bounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym) := by
  have hrNe0 : r ≠ 0 := Nat.ne_of_gt hr1
  have hParAnc : spec.loops.Ancestor (spec.loops.parentOf r) r :=
    LoopNest.Ancestor.step hrNe0 (LoopNest.Ancestor.refl _)
  have hRootAnc : spec.loops.Ancestor 0 r := LoopNest.root_ancestor hv.tree_wf hrLt
  obtain ⟨_, _, hCropsValid⟩ := hv.loopCrops_valid r hr1 hrLt
  obtain ⟨lvVal, hLv⟩ := hLvBound
  obtain ⟨sVal, hStepSan⟩ := hStepEval
  have hStepCur : evalPureInt fnEnv curEnv step = .ok sVal := by
    rw [evalPureInt_agreeOn fnEnv step (fun v hvm => hAgree0 v (hStepSafe.2.2 v hvm))]
    exact hStepSan
  set tile : IntervalExpr := ⟨some (.var (sched.loopVar r)), some (.sub (.add (.var (sched.loopVar r)) step) (.const 1))⟩
  have hTileSafe : IntervalSafe (OkVarAtScope spec sched san r) tile := by
    have hLvOk := okVarAtScope_loopVar hv hwf hInit hr1 hrLt
    have hStepR := exprSafe_mono (fun _ => okVarAtScope_mono hRootAnc) hStepSafe
    refine ⟨fun e he => ?_, fun e he => ?_⟩
    · simp only [tile, Option.some.injEq] at he; subst he
      exact ⟨rfl, rfl, fun v hvm => by simp [exprMentionsVar] at hvm; subst hvm; exact hLvOk⟩
    · simp only [tile, Option.some.injEq] at he; subst he
      refine ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStepR.1],
              by simp [Expr.sub, Expr.add, exprHasNoBufField, hStepR.2.1], fun v hvm => ?_⟩
      simp only [Expr.sub, Expr.add, exprMentionsVar, Bool.or_eq_true, beq_iff_eq, Bool.or_false] at hvm
      rcases hvm with rfl | hms
      · exact hLvOk
      · exact hStepR.2.2 v hms
  have hTileSafeT : IntervalSafe (fun _ => True) tile :=
    ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe.1 e he),
     fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe.2 e he)⟩
  have hTileEval : evalPureInterval fnEnv curEnv tile = .ok (some lvVal, some (lvVal + sVal - 1)) := by
    have hEvLv : evalPureInt fnEnv curEnv (.var (sched.loopVar r)) = .ok lvVal := by
      simp [evalPureInt, evalPureExpr, evalExpr, hLv, bind, Except.bind, Except.map]
    have hEvAdd : evalPureInt fnEnv curEnv (.add (.var (sched.loopVar r)) step) = .ok (lvVal + sVal) :=
      evalPureInt_binOp (op := .add) hStepSafe.1 hEvLv hStepCur
    have hEvSub : evalPureInt fnEnv curEnv (.sub (.add (.var (sched.loopVar r)) step) (.const 1)) = .ok (lvVal + sVal - 1) :=
      evalPureInt_binOp (op := .sub) rfl hEvAdd (evalPureInt_const fnEnv curEnv 1)
    exact (evalPureInterval_iff ..).mpr ⟨hEvLv, hEvSub⟩
  unfold analyzeOneLoop at hRun
  simp only [bind, Except.bind] at hRun
  split at hRun
  · simp at hRun
  · split at hRun
    · split at hRun
      · simp at hRun
      · rename_i curBounds0 hFoldCB0
        split at hRun
        · simp at hRun
        · rename_i pFin hFoldLF
          rcases pFin with ⟨curBounds, reqFin⟩
          simp only [Except.ok.injEq] at hRun; subst hRun
          -- 1. `curBounds0` satisfies `BoxSafe`, `isBoundedBox` (for non-inputs), and `BoxDimSub` (for non-constants)
          let PCB0M (_ : List (Var × Nat)) (cb : List (Var × BoxExpr)) : Prop :=
            ∀ b ∈ spec.buffers, b.constant.isNone = true →
              ∀ box, getBoxAssoc cb b.sym = some box →
                BoxSafe (OkVarAtScope spec sched san r) box ∧
                (b.sym ∉ spec.inputs → isBoundedBox box = true) ∧
                BoxDimSub fnEnv curEnv box (reqBox b.sym)
          have hCB0M : PCB0M (sched.loopCrops r) curBounds0 := by
            refine foldlM_except_inv (P := PCB0M) (sched.loopCrops r) parentBounds curBounds0 ?_ ?_ hFoldCB0
            · intro b hb hnc box hget
              obtain ⟨bx, hbx, _, hSf, hBnd⟩ := hParComplete b hb
              rw [hget, Option.some.injEq] at hbx; subst hbx
              refine ⟨fun iv hiv =>
                let ⟨a, c⟩ := hSf iv hiv
                ⟨fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (a e he),
                 fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (c e he)⟩,
                hBnd, hParSub b hb hnc box hget⟩
            · intro done p rem cbA cbB hSplit hA hStep
              rcases p with ⟨buf, dim⟩
              have hpMem : (buf, dim) ∈ sched.loopCrops r := by rw [hSplit]; simp
              obtain ⟨fP, bP, hProd, hfb, hdLt, _, _, _⟩ := hCropsValid buf dim hpMem
              have hbPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
              obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
              have hNotInP : bP.sym ∉ spec.inputs := fun hi => by
                obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid bP.sym hi
                exact hNoP fP hfP oP hoP (hoEq.trans hbPMem.2.symm)
              have hNotConstP : bP.constant.isNone = true := by
                cases hc : bP.constant with | none => rfl | some _ =>
                exact absurd (hoEq.trans hbPMem.2.symm) ((hv.buffers_disjoint_args_lets bP hbPMem.1).2.2 (by simp [hc]) fP hfP oP hoP)
              cases hpb : getBoxAssoc cbA buf with | none => simp [hpb] at hStep | some pb =>
              simp only [hpb] at hStep
              cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
              simp only [hpiv, Except.ok.injEq] at hStep; subst hStep
              have hpbB : getBoxAssoc cbA bP.sym = some pb := hbPMem.2 ▸ hpb
              obtain ⟨hPbSafe, hPbBnd, hPbSub⟩ := hA bP hbPMem.1 hNotConstP pb hpbB
              have hPivSafe := hPbSafe piv (List.mem_of_getElem? hpiv)
              have hPivBnd := List.all_eq_true.mp (hPbBnd hNotInP) piv (List.mem_of_getElem? hpiv)
              have hCropBnd : isBoundedInterval (IntervalExpr.intersect piv tile) = true := by
                simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hPivBnd
                rcases hPivBnd with ⟨⟨la, hla⟩, ⟨ha, hha⟩⟩
                simp [IntervalExpr.intersect, tile, hla, hha, isBoundedInterval]
              intro b hb hnc box hget
              by_cases hbs : b.sym = buf
              · have hbEq : b = bP := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                  ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbPMem.1, hbPMem.2.trans hbs.symm⟩))
                subst hbEq
                rw [hbs, getBoxAssoc_set_self, Option.some.injEq] at hget; subst hget
                refine ⟨fun iv hiv => by
                    rcases mem_list_set_imp hiv with hOld | rfl
                    · exact hPbSafe iv hOld
                    · exact intervalSafe_intersect hPivSafe hTileSafe,
                  fun _ => by
                    unfold isBoundedBox; rw [List.all_eq_true]
                    intro iv hiv; rcases mem_list_set_imp hiv with hOld | rfl
                    · exact List.all_eq_true.mp (hPbBnd hNotInP) iv hOld
                    · exact hCropBnd,
                  ⟨by simp [hPbSub.1], fun d siv civ hsiv hciv => ?_⟩⟩
                by_cases hdeq : d = dim
                · subst hdeq
                  have hlt : d < pb.length := (List.getElem?_eq_some_iff.mp hpiv).1
                  simp only [List.getElem?_set_self hlt, Option.some.injEq] at hsiv; subst hsiv
                  obtain ⟨oiP, hEvP, hSubP⟩ := hPbSub.2 d piv civ hpiv hciv
                  have hEvI := evalPureInterval_intersect hTileSafeT hEvP hTileEval
                  exact ⟨_, hEvI, optIntervalSubset_trans (optIntervalIntersect_subset_left oiP _) hSubP⟩
                · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hsiv
                  exact hPbSub.2 d siv civ hsiv hciv
              · rw [getBoxAssoc_set_ne _ _ hbs] at hget; exact hA b hb hnc box hget
          -- 2. `loopPropagateFunc` fold preserves `BoxSafe`, `isBoundedBox`, and `BoxDimSub`!
          let PLFM (_ : List FuncId) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop :=
            (∀ b ∈ spec.buffers, b.constant.isNone = true →
              ∀ box, getBoxAssoc st.1 b.sym = some box →
                BoxSafe (OkVarAtScope spec sched san r) box ∧
                (b.sym ∉ spec.inputs → isBoundedBox box = true) ∧
                BoxDimSub fnEnv curEnv box (reqBox b.sym)) ∧
            (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc st.2 b.sym = some box →
              BoxSafe (OkVarAtScope spec sched san r) box ∧ BoxDimSub fnEnv curEnv box (reqBox b.sym))
          have hLFM : PLFM (sched.loopFuncs r) (curBounds, reqFin) := by
            refine foldlM_except_inv (f := loopPropagateFunc spec sanFuncs r (sched.loopCrops r) parentBounds)
              (P := PLFM) (sched.loopFuncs r) (curBounds0, []) (curBounds, reqFin) ?_ ?_ hFoldLF
            · exact ⟨hCB0M, by simp [getBoxAssoc]⟩
            · intro done fid rem ⟨cb0, rq0⟩ ⟨cb2, rq2⟩ _ ⟨hCb0, hRq0⟩ hStep
              unfold loopPropagateFunc at hStep
              simp only [bind, Except.bind] at hStep
              cases hFindSf : sanFuncs.find? (fun x => x.orig.id == fid) with
              | none => simp [hFindSf] at hStep
              | some sf =>
                simp only [hFindSf] at hStep
                have hsfMem := List.mem_of_find?_eq_some hFindSf
                have hfMem := hsfr.mem_spec sf hsfMem
                split at hStep
                · simp at hStep
                · rename_i cb1 hOutFold
                  split at hStep
                  · simp at hStep
                  · rename_i outBoxes hOutBoxes
                    split at hStep
                    · simp at hStep
                    · rename_i rq1 hInFold
                      -- Step A: `cb1` preserves `BoxSafe`, `isBoundedBox`, `BoxDimSub`
                      have hCb1 : ∀ b ∈ spec.buffers, b.constant.isNone = true →
                          ∀ box, getBoxAssoc cb1 b.sym = some box →
                            BoxSafe (OkVarAtScope spec sched san r) box ∧
                            (b.sym ∉ spec.inputs → isBoundedBox box = true) ∧
                            BoxDimSub fnEnv curEnv box (reqBox b.sym) := by
                        let POutLM (_ : List FuncOutput) (cb : List (Var × BoxExpr)) : Prop :=
                          ∀ b ∈ spec.buffers, b.constant.isNone = true →
                            ∀ box, getBoxAssoc cb b.sym = some box →
                              BoxSafe (OkVarAtScope spec sched san r) box ∧
                              (b.sym ∉ spec.inputs → isBoundedBox box = true) ∧
                              BoxDimSub fnEnv curEnv box (reqBox b.sym)
                        suffices h : POutLM sf.orig.outputs cb1 from h
                        refine foldlM_except_inv (P := POutLM) sf.orig.outputs cb0 cb1 hCb0 ?_ hOutFold
                        intro doneO o remO cbA cbB _ hA hStepO
                        by_cases hSkip : (decide (o.buffer ∈ spec.outputs) || (sched.loopCrops r).any (fun p => p.1 == o.buffer)) = true
                        · simp only [hSkip, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO; exact hA
                        · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hStepO
                          cases hfb : spec.findBuffer? o.buffer with | none => simp [hfb] at hStepO | some bExpr =>
                          simp only [hfb] at hStepO
                          cases hpb : getBoxAssoc parentBounds o.buffer with | none => simp [hpb] at hStepO | some pb =>
                          simp only [hpb] at hStepO
                          set reqB := match getBoxAssoc rq0 o.buffer with
                            | some rb => boxIntersect rb pb
                            | none => List.replicate bExpr.dims.length emptyIntervalExpr
                          by_cases hBad : (reqB.length != bExpr.dims.length || !isBoundedBox reqB) = true
                          · simp [hBad] at hStepO
                          · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepO; subst hStepO
                            have hbExprMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                            have hBndReq : isBoundedBox reqB = true := by
                              cases h0 : isBoundedBox reqB with | true => rfl | false => simp [h0] at hBad
                            obtain ⟨pb', hpb', _, hPbSafe, _⟩ := hParComplete bExpr hbExprMem.1
                            have hpbB : getBoxAssoc parentBounds bExpr.sym = some pb := hbExprMem.2 ▸ hpb
                            rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
                            have hPbSafeR : BoxSafe (OkVarAtScope spec sched san r) pb := fun iv hiv =>
                              let ⟨a, c⟩ := hPbSafe iv hiv
                              ⟨fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (a e he),
                               fun e he => exprSafe_mono (fun _ => okVarAtScope_mono hParAnc) (c e he)⟩
                            intro b hb hnc box hget
                            by_cases hbs : b.sym = o.buffer
                            · have hbEq : b = bExpr := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                                ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbExprMem.1, hbExprMem.2.trans hbs.symm⟩))
                              subst hbEq
                              rw [hbs, getBoxAssoc_set_self, Option.some.injEq] at hget; subst hget
                              have hPbSub := hParSub b hb hnc pb hpbB
                              cases hrq : getBoxAssoc rq0 o.buffer with
                              | none =>
                                simp only [reqB, hrq]
                                refine ⟨boxSafe_replicate_empty _, fun _ => isBoundedBox_emptyReplicate _, ?_⟩
                                rw [← hReq.ranks b hb]; exact boxDimSub_emptyReplicate fnEnv curEnv _
                              | some rb =>
                                simp only [reqB, hrq]
                                obtain ⟨hRbSafe, hRbSub⟩ := hRq0 b hb rb (hbExprMem.2 ▸ hrq)
                                exact ⟨boxIntersect_safe hRbSafe hPbSafeR, fun _ => by simpa [reqB, hrq] using hBndReq,
                                  boxDimSub_boxIntersect (boxSafe_true_of_okVar hPbSafeR) hRbSub hPbSub⟩
                            · rw [getBoxAssoc_set_ne _ _ hbs] at hget; exact hA b hb hnc box hget
                      -- `outBoxes` properties for `computeInputBounds_dimSub_reqBox`
                      have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc cb1 o.buffer) = some outBoxes :=
                        mapM_option_of_except (fun o ob ho => by
                          cases h0 : getBoxAssoc cb1 o.buffer with
                          | none => simp [h0] at ho
                          | some b => simp only [h0, Except.ok.injEq] at ho; subst ho; rfl) hOutBoxes
                      obtain ⟨hLenOB, hMapOB⟩ := mapM_option_getElem hOutBoxesOpt
                      have hOBProps : ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr),
                          sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
                          BoxSafe (fun _ => True) ob ∧ isBoundedBox ob = true ∧ BoxDimSub fnEnv curEnv ob (reqBox o.buffer) := by
                        intro j o ob hgo hgob
                        obtain ⟨ob', hob', hget⟩ := hMapOB j o hgo
                        rw [hgob, Option.some.injEq] at hob'; subst hob'
                        have hoMem := List.mem_of_getElem? hgo
                        obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
                        have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                        have hNotIn : b.sym ∉ spec.inputs := fun hi => by
                          obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi
                          exact hNoP sf.orig hfMem o hoMem hbMem.2.symm
                        have hNotConst : b.constant.isNone = true := by
                          cases hc : b.constant with | none => rfl | some _ =>
                          exact absurd hbMem.2.symm ((hv.buffers_disjoint_args_lets b hbMem.1).2.2 (by simp [hc]) sf.orig hfMem o hoMem)
                        obtain ⟨hSf, hBnd, hSub⟩ := hCb1 b hbMem.1 hNotConst ob (hbMem.2 ▸ hget)
                        exact ⟨boxSafe_true_of_okVar hSf, hBnd hNotIn, hbMem.2 ▸ hSub⟩
                      have hUnionMonoL : ∀ (rqA : List (Var × BoxExpr)) (inBuf : BufferExpr) (addBox : BoxExpr),
                          inBuf ∈ spec.buffers →
                          (∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rqA b.sym = some box →
                            BoxSafe (OkVarAtScope spec sched san r) box ∧ BoxDimSub fnEnv curEnv box (reqBox b.sym)) →
                          BoxSafe (OkVarAtScope spec sched san r) addBox →
                          BoxDimSub fnEnv curEnv addBox (reqBox inBuf.sym) →
                          ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) b.sym = some box →
                            BoxSafe (OkVarAtScope spec sched san r) box ∧ BoxDimSub fnEnv curEnv box (reqBox b.sym) := by
                        intro rqA inBuf addBox hInBufMem hA hAddSafe hAddSub b hb box hget
                        by_cases hbs : b.sym = inBuf.sym
                        · have hbEq : b = inBuf := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                            ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, hbs.symm⟩))
                          subst hbEq
                          rw [getBoxAssoc_union_self] at hget
                          cases hprev : getBoxAssoc rqA b.sym with
                          | none => simp only [hprev, Option.some.injEq] at hget; subst hget; exact ⟨hAddSafe, hAddSub⟩
                          | some prev =>
                            simp only [hprev, Option.some.injEq] at hget; subst hget
                            obtain ⟨hPSafe, hPSub⟩ := hA b hb prev hprev
                            exact ⟨boxUnion_safe hPSafe hAddSafe,
                              boxDimSub_boxUnion (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hPSub hAddSub⟩
                        · rw [getBoxAssoc_union_ne _ _ hbs] at hget; exact hA b hb box hget
                      -- Step B: `rq1` preserves `BoxSafe` and `BoxDimSub`
                      have hRq1 : ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq1 b.sym = some box →
                          BoxSafe (OkVarAtScope spec sched san r) box ∧ BoxDimSub fnEnv curEnv box (reqBox b.sym) := by
                        let PInLM (_ : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
                          ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc rq b.sym = some box →
                            BoxSafe (OkVarAtScope spec sched san r) box ∧ BoxDimSub fnEnv curEnv box (reqBox b.sym)
                        suffices h : PInLM sf.inputs rq1 from h
                        refine foldlM_except_inv (P := PInLM) sf.inputs rq0 rq1 hRq0 ?_ hInFold
                        intro doneI sinp remI rqA rqB hSplitI hA hStepI
                        have hsinpMem : sinp ∈ sf.inputs := by rw [hSplitI]; simp
                        cases hfb : spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hStepI | some inBuf =>
                        simp only [hfb] at hStepI
                        have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                        by_cases hInt : (!(inBuf.sym ∈ spec.inputs) && inBuf.constant.isNone) = true
                        · simp only [hInt, ↓reduceIte] at hStepI
                          set rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
                          by_cases hBad : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true
                          · simp [hBad] at hStepI
                          · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepI; subst hStepI
                            have hRawLen : rawIn.length = inBuf.dims.length := by
                              cases h0 : (rawIn.length != inBuf.dims.length) with
                              | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
                            have hRawSafe : BoxSafe (OkVarAtScope spec sched san r) rawIn :=
                              computeInputBounds_safe_at_scope hv hsfr hrLt hsfMem hsinpMem (fun ob hob => by
                                obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hob
                                have hjO : j < sf.orig.outputs.length := by omega
                                obtain ⟨ob', hob', hget⟩ := hMapOB j sf.orig.outputs[j] (List.getElem?_eq_getElem hjO)
                                rw [List.getElem?_eq_getElem hj, hgj, Option.some.injEq] at hob'; subst hob'
                                obtain ⟨b, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hjO)
                                have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
                                have hncO : b.constant.isNone = true := by
                                  cases hc : b.constant with | none => rfl | some _ =>
                                  exact absurd hbM.2.symm ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hc]) sf.orig hfMem _ (List.getElem_mem hjO))
                                exact (hCb1 b hbM.1 hncO ob (hbM.2 ▸ hget)).1)
                            have hRawDimSub := computeInputBounds_dimSub_reqBox hv hsfr hEv hExt hInit hSound
                              hAgree0 hReq hsfMem hLenOB hOBProps hsinpMem
                            exact hUnionMonoL rqA inBuf rawIn hInBufMem.1 hA hRawSafe
                              ⟨by rw [hRawLen, hReq.ranks inBuf hInBufMem.1], hInBufMem.2 ▸ hRawDimSub⟩
                        · simp only [hInt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStepI; subst hStepI; exact hA
                      -- Step C: padded copy step in `hStep`
                      cases hk : sf.orig.kind with
                      | call _ _ _ =>
                        simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                        exact ⟨hCb1, hRq1⟩
                      | copy copyOp isPadded =>
                        cases isPadded with
                        | false =>
                          simp only [hk, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩
                          exact ⟨hCb1, hRq1⟩
                        | true =>
                          cases hsi : sf.inputs with
                          | nil => simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hCb1, hRq1⟩
                          | cons s0 r0 =>
                            cases r0 with
                            | nil => simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hCb1, hRq1⟩
                            | cons padInp r1 =>
                              cases r1 with
                              | cons _ _ => simp only [hk, hsi, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hCb1, hRq1⟩
                              | nil =>
                                cases hobL : outBoxes with
                                | nil => simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hCb1, hRq1⟩
                                | cons ob rOB =>
                                  cases rOB with
                                  | cons _ _ => simp only [hk, hsi, hobL, Except.ok.injEq, Prod.mk.injEq] at hStep; rcases hStep with ⟨rfl, rfl⟩; exact ⟨hCb1, hRq1⟩
                                  | nil =>
                                    simp only [hk, hsi, hobL] at hStep
                                    cases hfbP : spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hStep | some padBuf =>
                                    simp only [hfbP] at hStep
                                    by_cases hIntP : (!(padBuf.sym ∈ spec.inputs) && padBuf.constant.isNone) = true
                                    · simp only [hIntP, ↓reduceIte] at hStep
                                      set padDemand := ob.take padBuf.dims.length
                                      by_cases hBadP : (padDemand.length != padBuf.dims.length || !isBoundedBox padDemand) = true
                                      · simp [hBadP] at hStep
                                      · simp only [hBadP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStep
                                        rcases hStep with ⟨rfl, rfl⟩
                                        have hPadBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                                        have hPadLen : padDemand.length = padBuf.dims.length := by
                                          cases h0 : (padDemand.length != padBuf.dims.length) with
                                          | true => simp [h0] at hBadP | false => exact bne_eq_false_iff_eq.mp h0
                                        have hOut1 : sf.orig.outputs.length = 1 := by rw [← hLenOB, hobL]; rfl
                                        cases hfOut : sf.orig.outputs with
                                        | nil => simp [hfOut] at hOut1
                                        | cons o rO =>
                                          cases rO with
                                          | cons _ _ => simp [hfOut] at hOut1
                                          | nil =>
                                            have hO0 : sf.orig.outputs[0]? = some o := by rw [hfOut]; rfl
                                            have hOb0 : outBoxes[0]? = some ob := by rw [hobL]; rfl
                                            obtain ⟨_, _, hObSub⟩ := hOBProps 0 o ob hO0 hOb0
                                            have hObSafe : BoxSafe (OkVarAtScope spec sched san r) ob := by
                                              obtain ⟨ob', hob', hget⟩ := hMapOB 0 o hO0
                                              rw [hOb0, Option.some.injEq] at hob'; subst hob'
                                              obtain ⟨bO, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by rw [hfOut]; simp)
                                              have hbOM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
                                              have hncO : bO.constant.isNone = true := by
                                                cases hc : bO.constant with | none => rfl | some _ =>
                                                exact absurd hbOM.2.symm ((hv.buffers_disjoint_args_lets bO hbOM.1).2.2 (by simp [hc]) sf.orig hfMem o (by rw [hfOut]; simp))
                                              exact (hCb1 bO hbOM.1 hncO ob (hbOM.2 ▸ hget)).1
                                            have hOrigPadGet : sf.orig.inputs[1]? = some padInp.orig := by
                                              have h1 : sf.inputs[1]? = some padInp := by rw [hsi]; rfl
                                              have hlenI := hsfr.inputs_len sf hsfMem
                                              have hlt1 : 1 < sf.orig.inputs.length := by rw [← hlenI, hsi]; simp
                                              obtain ⟨hOrigP, _⟩ := hsfr.inputs_safe sf hsfMem 1 padInp sf.orig.inputs[1] h1 (List.getElem?_eq_getElem hlt1)
                                              rw [hOrigP]; exact List.getElem?_eq_getElem hlt1
                                            have hPadSub : BoxDimSub fnEnv curEnv padDemand (reqBox padBuf.sym) := by
                                              refine ⟨by rw [hPadLen, hReq.ranks padBuf hPadBufMem.1], fun d siv civ hsiv hciv => ?_⟩
                                              have hdLt : d < padBuf.dims.length := by
                                                have := (List.getElem?_eq_some_iff.mp hsiv).1; omega
                                              have hTake : padDemand[d]? = ob[d]? := by simp [padDemand, hdLt]
                                              rw [hTake] at hsiv
                                              have hdLtOb : d < ob.length := (List.getElem?_eq_some_iff.mp hsiv).1
                                              have hdLtReqO : d < (reqBox o.buffer).length := by rw [← hObSub.1]; exact hdLtOb
                                              obtain ⟨oi, hoiEval, hoiSub⟩ := hObSub.2 d siv (reqBox o.buffer)[d] hsiv (List.getElem?_eq_getElem hdLtReqO)
                                              have hCovP := hReq.padded_cov sf.orig hfMem copyOp hk o (by rw [hfOut]; simp)
                                                padInp.orig hOrigPadGet d (reqBox o.buffer)[d] civ
                                                (List.getElem?_eq_getElem hdLtReqO) (hPadBufMem.2 ▸ hciv)
                                              exact ⟨oi, hoiEval, optIntervalSubset_trans hoiSub hCovP⟩
                                            exact ⟨hCb1, hUnionMonoL rq1 padBuf padDemand hPadBufMem.1 hRq1 (boxSafe_take hObSafe _) hPadSub⟩
                                    · simp only [hIntP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStep
                                      rcases hStep with ⟨rfl, rfl⟩; exact ⟨hCb1, hRq1⟩
          obtain ⟨hFinCb, _⟩ := hLFM
          exact fun b hb hnc box hget => (hFinCb b hb hnc box hget).2.2
    · simp at hRun

/-! ### Section 3b: Multi-Loop Analysis, Buffer Nodes, & Top-Level Stage 2 Theorems -/

theorem boxHasNoBufSyms_imp {bufSyms : List Var} {box : BoxExpr}
    (h : boxHasNoBufSyms bufSyms box = true) :
    ∀ iv ∈ box,
      (∀ e, iv.min = some e → exprHasNoBufField e = true → ∀ v, exprMentionsVar v e = true → v ∉ bufSyms) ∧
      (∀ e, iv.max = some e → exprHasNoBufField e = true → ∀ v, exprMentionsVar v e = true → v ∉ bufSyms) := by
  intro iv hiv
  unfold boxHasNoBufSyms at h
  have h1 := List.all_eq_true.mp h iv hiv
  unfold intervalHasNoBufSyms at h1
  simp only [Bool.and_eq_true] at h1
  constructor
  · intro e he hnb v hvm
    rw [he] at h1
    exact exprHasNoBufSyms_imp hnb h1.1 hvm
  · intro e he hnb v hvm
    rw [he] at h1
    exact exprHasNoBufSyms_imp hnb h1.2 hvm

/-- Helper: lookup in a list of `ScopeAnalysis` whose `k`-th element has `ref = k + 1`. -/
theorem findScope?_eq_getElem? {scopes : List ScopeAnalysis}
    (hRef : ∀ k < scopes.length, ∃ sa, scopes[k]? = some sa ∧ sa.ref = k + 1)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLe : r ≤ scopes.length) :
    scopes.find? (fun sa => sa.ref == r) = scopes[r - 1]? := by
  suffices ∀ (offset : Nat) (xs : List ScopeAnalysis),
      (∀ k < xs.length, ∃ sa, xs[k]? = some sa ∧ sa.ref = offset + k + 1) →
      ∀ (q : Nat), offset + 1 ≤ q → q ≤ offset + xs.length →
      xs.find? (fun sa => sa.ref == q) = xs[q - offset - 1]? by
    have h0 := this 0 scopes (by simpa using hRef) r hr1 (by simpa using hrLe)
    simpa using h0
  intro offset xs
  induction xs generalizing offset with
  | nil => intro _ q h1 h2; simp at h2; omega
  | cons hd tl ih =>
    intro hR q h1 h2
    obtain ⟨sa0, h0, hRef0⟩ := hR 0 (by simp)
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h0; subst h0
    by_cases heq : q = offset + 1
    · subst heq
      simp [hRef0]
    · have hne : (hd.ref == q) = false := beq_false_of_ne (by
        have hEq : (hd.ref : Nat) = offset + 0 + 1 := hRef0
        intro h; exact heq (h.symm.trans hEq))
      have hSub : q - offset - 1 = (q - (offset + 1) - 1) + 1 := by omega
      rw [List.find?_cons, hne, hSub, List.getElem?_cons_succ]
      apply ih (offset + 1) _ q (by omega) (by simp at h2; omega)
      intro k hk
      obtain ⟨sa', hget', hr'⟩ := hR (k + 1) (by simp; omega)
      simp only [List.getElem?_cons_succ] at hget'
      exact ⟨sa', hget', by rw [hr', ← Nat.add_assoc, Nat.add_right_comm offset k 1]⟩

/-- Helper: `LoopNest.get? r = spec.loops.loops[r - 1]?` for `r ≥ 1`. -/
theorem loopNest_get?_eq {nest : LoopNest} {r : LoopRef} (hr1 : 1 ≤ r) :
    nest.get? r = nest.loops[r - 1]? := by
  have hne : (r == 0) = false := beq_false_of_ne (Nat.ne_of_gt hr1)
  simp [LoopNest.get?, hne]

/-- Certification of `analyzeAllLoops` over `sanLoops.zipIdx` using `TreeWellFormed.parent_lt`. -/
theorem analyzeAllLoops_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {rootBounds : List (Var × BoxExpr)} {sanLoops : List (Expr × Expr)}
    {scopes : List ScopeAnalysis}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hLenLoops : sanLoops.length = spec.loops.loops.length)
    (hLoopsSafe : ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode),
      sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
      ExprSafe (OkVarAtScope spec sched san 0) p.1 ∧
      ExprSafe (OkVarAtScope spec sched san 0) p.2)
    (hRootComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc rootBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san 0) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hRun : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops = .ok scopes) :
    scopes.length = spec.loops.loops.length ∧
    (∀ k < scopes.length, ∃ sa, scopes[k]? = some sa ∧ sa.ref = k + 1) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size →
      ∃ sa p node, scopes.find? (fun s => s.ref == r) = some sa ∧
        sanLoops[r - 1]? = some p ∧ spec.loops.get? r = some node ∧
        sa.ref = r ∧ sa.loopVar = sched.loopVar r ∧ sa.step = p.1 ∧ sa.maxWorkers = p.2 ∧
        IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) sa.loopBounds ∧
        isBoundedInterval sa.loopBounds = true ∧
        (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc sa.bounds b.sym = some box ∧
          box.length = b.dims.length ∧
          BoxSafe (OkVarAtScope spec sched san r) box ∧
          (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
        (let parBounds := if spec.loops.parentOf r == 0 then rootBounds
            else ((scopes.find? (fun s => s.ref == spec.loops.parentOf r)).map (·.bounds)).getD [];
          (∀ buf dim, (buf, dim) ∈ sched.loopCrops r →
            ∀ parBox piv, getBoxAssoc parBounds buf = some parBox → parBox[dim]? = some piv →
              ∀ fnEnv env lbLo lbHi,
                evalPureInterval fnEnv env sa.loopBounds = .ok (some lbLo, some lbHi) →
                ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                  OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)) ∧
          (∀ b ∈ spec.buffers, ∀ parBox curBox,
            getBoxAssoc parBounds b.sym = some parBox →
            getBoxAssoc sa.bounds b.sym = some curBox →
            (b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox) ∧
            (∀ dim, (b.sym, dim) ∈ sched.loopCrops r →
              ∃ piv, parBox[dim]? = some piv ∧
                let tile : IntervalExpr :=
                  ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
                curBox = parBox.set dim (IntervalExpr.intersect piv tile)) ∧
            ((∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              (b.sym ∈ spec.outputs ∨
                ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (sched.computeAt f.id)) →
              curBox = parBox) ∧
            (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
              (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (sched.computeAt f.id) →
                ∀ sg ∈ sanFuncs, sg.orig.id ∈ sched.loopFuncs r →
                  ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc sa.bounds o.buffer) = some outBoxes →
                    (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                      let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                      rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                      ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                        ∃ eRaw ePar, evalPureBox fnEnv env rawIn = .ok eRaw ∧
                          evalPureBox fnEnv env parBox = .ok ePar ∧
                          ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox ePar c →
                            MathBuf.CoordInOptBox eCur c) ∧
                    (∀ copyOp o ob padInp,
                      sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                      sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                      ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                        ∃ ePad ePar, evalPureBox fnEnv env (ob.take b.dims.length) = .ok ePad ∧
                          evalPureBox fnEnv env parBox = .ok ePar ∧
                          ∀ c : Coord, MathBuf.CoordInOptBox ePad c → MathBuf.CoordInOptBox ePar c →
                            MathBuf.CoordInOptBox eCur c)) ∧
            (b.sym ∉ spec.outputs → (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
              curBox = parBox ∨ curBox = List.replicate b.dims.length emptyIntervalExpr)))) := by
  unfold analyzeAllLoops at hRun
  let PSc (done : List ((Expr × Expr) × Nat)) (sc : List ScopeAnalysis) : Prop :=
    sc.length = done.length ∧
    (∀ k < sc.length, ∃ sa, sc[k]? = some sa ∧ sa.ref = k + 1) ∧
    (∀ r, 1 ≤ r → r ≤ sc.length →
      ∃ sa p node, sc.find? (fun s => s.ref == r) = some sa ∧
        sanLoops[r - 1]? = some p ∧ spec.loops.get? r = some node ∧
        sa.ref = r ∧ sa.loopVar = sched.loopVar r ∧ sa.step = p.1 ∧ sa.maxWorkers = p.2 ∧
        IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) sa.loopBounds ∧
        isBoundedInterval sa.loopBounds = true ∧
        (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc sa.bounds b.sym = some box ∧
          box.length = b.dims.length ∧
          BoxSafe (OkVarAtScope spec sched san r) box ∧
          (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
        (let parBounds := if spec.loops.parentOf r == 0 then rootBounds
            else ((sc.find? (fun s => s.ref == spec.loops.parentOf r)).map (·.bounds)).getD [];
          (∀ buf dim, (buf, dim) ∈ sched.loopCrops r →
            ∀ parBox piv, getBoxAssoc parBounds buf = some parBox → parBox[dim]? = some piv →
              ∀ fnEnv env lbLo lbHi,
                evalPureInterval fnEnv env sa.loopBounds = .ok (some lbLo, some lbHi) →
                ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                  OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)) ∧
          (∀ b ∈ spec.buffers, ∀ parBox curBox,
            getBoxAssoc parBounds b.sym = some parBox →
            getBoxAssoc sa.bounds b.sym = some curBox →
            (b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox) ∧
            (∀ dim, (b.sym, dim) ∈ sched.loopCrops r →
              ∃ piv, parBox[dim]? = some piv ∧
                let tile : IntervalExpr :=
                  ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
                curBox = parBox.set dim (IntervalExpr.intersect piv tile)) ∧
            ((∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              (b.sym ∈ spec.outputs ∨
                ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (sched.computeAt f.id)) →
              curBox = parBox) ∧
            (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
              (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (sched.computeAt f.id) →
                ∀ sg ∈ sanFuncs, sg.orig.id ∈ sched.loopFuncs r →
                  ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc sa.bounds o.buffer) = some outBoxes →
                    (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                      let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                      rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                      ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                        ∃ eRaw ePar, evalPureBox fnEnv env rawIn = .ok eRaw ∧
                          evalPureBox fnEnv env parBox = .ok ePar ∧
                          ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox ePar c →
                            MathBuf.CoordInOptBox eCur c) ∧
                    (∀ copyOp o ob padInp,
                      sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                      sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                      ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                        ∃ ePad ePar, evalPureBox fnEnv env (ob.take b.dims.length) = .ok ePad ∧
                          evalPureBox fnEnv env parBox = .ok ePar ∧
                          ∀ c : Coord, MathBuf.CoordInOptBox ePad c → MathBuf.CoordInOptBox ePar c →
                            MathBuf.CoordInOptBox eCur c)) ∧
            (b.sym ∉ spec.outputs → (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
              curBox = parBox ∨ curBox = List.replicate b.dims.length emptyIntervalExpr))))
  have hInv : PSc sanLoops.zipIdx scopes := by
    refine foldlM_except_inv (P := PSc) sanLoops.zipIdx [] scopes ?_ ?_ hRun
    · exact ⟨rfl, by simp, fun r h1 h2 => by simp at h2; omega⟩
    · intro done item rem sc0 sc1 hSplit ⟨hLen0, hRef0, hAll0⟩ hStep
      rcases item with ⟨⟨step, mw⟩, i⟩
      have hIdxLt : done.length < sanLoops.length := by
        have := congrArg List.length hSplit; simp at this; omega
      have hItemGet : sanLoops.zipIdx[done.length]? = some ((step, mw), i) := by rw [hSplit]; simp
      simp only [List.getElem?_zipIdx, List.getElem?_eq_getElem hIdxLt, Nat.zero_add,
        Option.map_some, Option.some.injEq, Prod.mk.injEq] at hItemGet
      rcases hItemGet with ⟨hPairEq, hIEq⟩
      subst hIEq
      have hr1 : 1 ≤ done.length + 1 := Nat.succ_pos _
      have hrLt : done.length + 1 < spec.loops.size := by unfold LoopNest.size; omega
      have hSanGet : sanLoops[done.length]? = some (step, mw) := by
        rw [List.getElem?_eq_getElem hIdxLt, hPairEq]
      have hNodeLt : done.length < spec.loops.loops.length := by omega
      have hNodeGet : spec.loops.loops[done.length]? = some spec.loops.loops[done.length] :=
        List.getElem?_eq_getElem hNodeLt
      obtain ⟨hStepSafe, hMwSafe⟩ := hLoopsSafe done.length (step, mw) _ hSanGet hNodeGet
      simp only [bind, Except.bind] at hStep
      set r : LoopRef := done.length + 1
      set par := spec.loops.parentOf r
      have hParLt : par < r := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
      have hStepUnpack : ∃ parBounds saNew,
          analyzeOneLoop spec sched sanFuncs r step mw parBounds = .ok saNew ∧
          sc1 = sc0 ++ [saNew] ∧
          parBounds = (if par == 0 then rootBounds else ((sc0.find? (fun s => s.ref == par)).map (·.bounds)).getD []) ∧
          (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parBounds b.sym = some box ∧
            box.length = b.dims.length ∧
            BoxSafe (OkVarAtScope spec sched san par) box ∧
            (b.sym ∉ spec.inputs → isBoundedBox box = true)) := by
        by_cases hPar0 : par = 0
        · simp only [hPar0, beq_self_eq_true, ↓reduceIte] at hStep
          cases hOne : analyzeOneLoop spec sched sanFuncs r step mw rootBounds with
          | error _ => simp [hOne] at hStep
          | ok saNew =>
            simp only [hOne, Except.ok.injEq] at hStep
            exact ⟨rootBounds, saNew, hOne, hStep.symm, by simp [hPar0], hPar0 ▸ hRootComplete⟩
        · have hParNe : (par == 0) = false := beq_false_of_ne hPar0
          simp only [hParNe, Bool.false_eq_true, ↓reduceIte] at hStep
          cases hFindP : sc0.find? (fun s => s.ref == par) with
          | none => simp [hFindP] at hStep
          | some saPar =>
            simp only [hFindP] at hStep
            cases hOne : analyzeOneLoop spec sched sanFuncs r step mw saPar.bounds with
            | error _ => simp [hOne] at hStep
            | ok saNew =>
              simp only [hOne, Except.ok.injEq] at hStep
              have hPar1 : 1 ≤ par := Nat.pos_of_ne_zero hPar0
              have hParLe : par ≤ sc0.length := Nat.le_of_lt_succ (hLen0 ▸ hParLt)
              obtain ⟨saP', _, _, hFP', _, _, _, _, _, _, _, _, hCompP, _⟩ := hAll0 par hPar1 hParLe
              rw [hFindP, Option.some.injEq] at hFP'; subst hFP'
              exact ⟨saPar.bounds, saNew, hOne, hStep.symm, by simp [hParNe], hCompP⟩
      obtain ⟨parBounds, saNew, hOneLoop, rfl, hParBoundsEq, hParComp⟩ := hStepUnpack
      obtain ⟨hRefN, hLvN, hStepN, hMwN, hLBSafeN, hLBBndN, hLBCovN, hCompN, hRelN⟩ :=
        analyzeOneLoop_props hv hwf hInit hsfr hr1 hrLt hStepSafe hParComp hOneLoop
      have hRef1 : ∀ k < (sc0 ++ [saNew]).length, ∃ sa, (sc0 ++ [saNew])[k]? = some sa ∧ sa.ref = k + 1 := by
        intro k hk
        simp only [List.length_append, List.length_singleton] at hk
        by_cases hkl : k < sc0.length
        · rw [List.getElem?_append_left hkl]; exact hRef0 k hkl
        · have hkeq : k = sc0.length := by omega
          subst hkeq; refine ⟨saNew, by simp, by rw [hRefN, hLen0]⟩
      have hFindPreserve : ∀ q, 1 ≤ q → q ≤ sc0.length →
          (sc0 ++ [saNew]).find? (fun s => s.ref == q) = sc0.find? (fun s => s.ref == q) := by
        intro q hq1 hqLe
        rw [findScope?_eq_getElem? hRef1 hq1 (by simp; exact Nat.le_succ_of_le hqLe),
            findScope?_eq_getElem? hRef0 hq1 hqLe,
            List.getElem?_append_left (Nat.sub_lt_left_of_lt_add hq1 (by rw [Nat.add_comm]; exact Nat.lt_succ_of_le hqLe))]
      refine ⟨by simp [hLen0], hRef1, fun q hq1 hqLe => ?_⟩
      simp only [List.length_append, List.length_singleton] at hqLe
      by_cases hqOld : q ≤ sc0.length
      · obtain ⟨saQ, pQ, ndQ, hFQ, hSanQ, hNdQ, h1, h2, h3, h4, h5, h6, h7, h8⟩ := hAll0 q hq1 hqOld
        have hParQLt : spec.loops.parentOf q < q :=
          LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hq1)
            (by unfold LoopNest.size; exact Nat.lt_of_le_of_lt (hLen0 ▸ hqOld) (by omega))
        have hParFindEq : (if spec.loops.parentOf q == 0 then rootBounds
            else (((sc0 ++ [saNew]).find? (fun s => s.ref == spec.loops.parentOf q)).map (·.bounds)).getD []) =
          (if spec.loops.parentOf q == 0 then rootBounds
            else ((sc0.find? (fun s => s.ref == spec.loops.parentOf q)).map (·.bounds)).getD []) := by
          by_cases hp0 : spec.loops.parentOf q = 0
          · simp [hp0]
          · have hpne : (spec.loops.parentOf q == 0) = false := beq_false_of_ne hp0
            simp only [hpne, Bool.false_eq_true, ↓reduceIte]
            rw [hFindPreserve _ (Nat.pos_of_ne_zero hp0) (Nat.le_of_lt (Nat.lt_of_lt_of_le hParQLt hqOld))]
        refine ⟨saQ, pQ, ndQ, by rw [hFindPreserve q hq1 hqOld]; exact hFQ, hSanQ, hNdQ, h1, h2, h3, h4, h5, h6, h7, ?_⟩
        dsimp only; rw [hParFindEq]; exact h8
      · have hqEq : q = r := by
          change (q : Nat) = done.length + 1
          have h1 : (q : Nat) ≤ sc0.length + 1 := hqLe
          have h2 : ¬ (q : Nat) ≤ sc0.length := hqOld
          omega
        subst hqEq
        have hFindNew : (sc0 ++ [saNew]).find? (fun s => s.ref == r) = some saNew := by
          rw [findScope?_eq_getElem? hRef1 hr1 (by simp [r, hLen0])]
          have hIdxEq : r - 1 = sc0.length := hLen0.symm
          simp [hIdxEq]
        have hParFindNew : (if par == 0 then rootBounds
            else (((sc0 ++ [saNew]).find? (fun s => s.ref == par)).map (·.bounds)).getD []) = parBounds := by
          rw [hParBoundsEq]
          by_cases hp0 : par = 0
          · simp [hp0]
          · have hpne : (par == 0) = false := beq_false_of_ne hp0
            simp only [hpne, Bool.false_eq_true, ↓reduceIte]
            rw [hFindPreserve par (Nat.pos_of_ne_zero hp0) (Nat.le_of_lt_succ (hLen0 ▸ hParLt))]
        refine ⟨saNew, (step, mw), spec.loops.loops[done.length], hFindNew,
          by simpa [r] using hSanGet, by rw [loopNest_get?_eq hr1]; simp [r, hNodeGet],
          hRefN, hLvN, hStepN, hMwN, hLBSafeN, hLBBndN, hCompN, ?_⟩
        dsimp only [par] at hParFindNew ⊢
        rw [hParFindNew]
        exact ⟨hLBCovN, hRelN⟩
  obtain ⟨hLenF, hRefF, hAllF⟩ := hInv
  have hLenExact : scopes.length = spec.loops.loops.length := by simpa [hLenLoops] using hLenF
  refine ⟨hLenExact, hRefF, fun r hr1 hrLt => hAllF r hr1 (by unfold LoopNest.size at hrLt; omega)⟩

/-- Unified monotonicity of `analyzeAllLoops` at any ancestor scope of `target` in `curEnv`:
    (1) For every analyzed loop `sa` with `Ancestor sa.ref target`, all non-constant `sa.bounds`
        satisfy `BoxDimSub fnEnv curEnv box (reqBox b.sym)`.
    (2) For every analyzed loop `sa` with `Ancestor (parentOf sa.ref) target` (note: does NOT
        require `curEnv (loopVar sa.ref)` to be bound!), `sa.loopBounds` evaluates cleanly in
        `curEnv` to `.ok (some lo, some hi)`. -/
theorem analyzeAllLoops_mono {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {rootBounds : List (Var × BoxExpr)} {sanLoops : List (Expr × Expr)}
    {scopes : List ScopeAnalysis}
    {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hEv : SanFuncsEvalEq fnEnv san rootEnv sanEnv sanFuncs)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope spec sched san 0 v → curEnv v = sanEnv v)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hLenLoops : sanLoops.length = spec.loops.loops.length)
    (hLoopsSafe : ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode),
      sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
      ExprSafe (OkVarAtScope spec sched san 0) p.1 ∧
      ExprSafe (OkVarAtScope spec sched san 0) p.2)
    (hStepsEval : ∀ (i : Nat) (p : Expr × Expr), sanLoops[i]? = some p → ∃ sVal : Int, evalPureInt fnEnv sanEnv p.1 = .ok sVal)
    (hRootComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc rootBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san 0) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hRootSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc rootBounds b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym))
    {target : LoopRef} (_hTargetLt : target < spec.loops.size)
    (hAncBound : ∀ a, 1 ≤ a → spec.loops.Ancestor a target → ∃ v : Int, curEnv (sched.loopVar a) = some (.int v))
    (hRun : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops = .ok scopes) :
    (∀ sa ∈ scopes, spec.loops.Ancestor sa.ref target →
      ∀ b ∈ spec.buffers, b.constant.isNone = true →
        ∀ box, getBoxAssoc sa.bounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym)) ∧
    (∀ sa ∈ scopes, spec.loops.Ancestor (spec.loops.parentOf sa.ref) target →
      ∃ lo hi, evalPureInterval fnEnv curEnv sa.loopBounds = .ok (some lo, some hi)) := by
  have hRootSubCur : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc rootBounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym) := by
    intro b hb hnc box hget
    obtain ⟨bx, hbx, _, hSf, _⟩ := hRootComplete b hb
    rw [hget, Option.some.injEq] at hbx; subst hbx
    exact boxDimSub_agreeOn hSf (fun v hv0 => (hAgree0 v hv0).symm) (hRootSub b hb hnc box hget)
  unfold analyzeAllLoops at hRun
  let PScM (done : List ((Expr × Expr) × Nat)) (sc : List ScopeAnalysis) : Prop :=
    sc.length = done.length ∧
    (∀ k < sc.length, ∃ sa, sc[k]? = some sa ∧ sa.ref = k + 1) ∧
    (∀ sa ∈ sc,
      (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc sa.bounds b.sym = some box ∧
        box.length = b.dims.length ∧
        BoxSafe (OkVarAtScope spec sched san sa.ref) box ∧
        (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
      (spec.loops.Ancestor sa.ref target →
        ∀ b ∈ spec.buffers, b.constant.isNone = true →
          ∀ box, getBoxAssoc sa.bounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym)) ∧
      (spec.loops.Ancestor (spec.loops.parentOf sa.ref) target →
        ∃ lo hi, evalPureInterval fnEnv curEnv sa.loopBounds = .ok (some lo, some hi)))
  have hInv : PScM sanLoops.zipIdx scopes := by
    refine foldlM_except_inv (P := PScM) sanLoops.zipIdx [] scopes ?_ ?_ hRun
    · exact ⟨rfl, by simp, by simp⟩
    · intro done item rem sc0 sc1 hSplit ⟨hLen0, hRef0, hAll0⟩ hStep
      rcases item with ⟨⟨step, mw⟩, i⟩
      have hIdxLt : done.length < sanLoops.length := by
        have := congrArg List.length hSplit; simp at this; omega
      have hItemGet : sanLoops.zipIdx[done.length]? = some ((step, mw), i) := by rw [hSplit]; simp
      simp only [List.getElem?_zipIdx, List.getElem?_eq_getElem hIdxLt, Nat.zero_add,
        Option.map_some, Option.some.injEq, Prod.mk.injEq] at hItemGet
      rcases hItemGet with ⟨hPairEq, hIEq⟩; subst hIEq
      have hr1 : 1 ≤ done.length + 1 := Nat.succ_pos _
      have hrLt : done.length + 1 < spec.loops.size := by unfold LoopNest.size; omega
      have hSanGet : sanLoops[done.length]? = some (step, mw) := by
        rw [List.getElem?_eq_getElem hIdxLt, hPairEq]
      have hNodeGet : spec.loops.loops[done.length]? = some spec.loops.loops[done.length] :=
        List.getElem?_eq_getElem (by omega)
      obtain ⟨hStepSafe, _⟩ := hLoopsSafe done.length (step, mw) _ hSanGet hNodeGet
      simp only [bind, Except.bind] at hStep
      set r : LoopRef := done.length + 1
      set par := spec.loops.parentOf r
      have hStepUnpack : ∃ parBounds saNew,
          analyzeOneLoop spec sched sanFuncs r step mw parBounds = .ok saNew ∧
          sc1 = sc0 ++ [saNew] ∧
          (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parBounds b.sym = some box ∧
            box.length = b.dims.length ∧
            BoxSafe (OkVarAtScope spec sched san par) box ∧
            (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
          (spec.loops.Ancestor par target →
            ∀ b ∈ spec.buffers, b.constant.isNone = true →
              ∀ box, getBoxAssoc parBounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym)) := by
        by_cases hp0 : par = 0
        · simp only [hp0, beq_self_eq_true, ↓reduceIte] at hStep
          cases hOne : analyzeOneLoop spec sched sanFuncs r step mw rootBounds with
          | error _ => simp [hOne] at hStep
          | ok saNew =>
            simp only [hOne, Except.ok.injEq] at hStep
            exact ⟨rootBounds, saNew, hOne, hStep.symm, hp0 ▸ hRootComplete, fun _ => hRootSubCur⟩
        · have hpne : (par == 0) = false := beq_false_of_ne hp0
          simp only [hpne, Bool.false_eq_true, ↓reduceIte] at hStep
          cases hFP : sc0.find? (fun s => s.ref == par) with
          | none => simp [hFP] at hStep
          | some saP =>
            simp only [hFP] at hStep
            cases hOne : analyzeOneLoop spec sched sanFuncs r step mw saP.bounds with
            | error _ => simp [hOne] at hStep
            | ok saNew =>
              simp only [hOne, Except.ok.injEq] at hStep
              have hRefP : saP.ref = par := by have hp := List.find?_some hFP; exact beq_iff_eq.mp hp
              have hPAll := hAll0 saP (List.mem_of_find?_eq_some hFP)
              exact ⟨saP.bounds, saNew, hOne, hStep.symm, hRefP ▸ hPAll.1, fun hAnc => hPAll.2.1 (hRefP ▸ hAnc)⟩
      obtain ⟨parBounds, saNew, hOneLoop, rfl, hParComp, hParSubOfAnc⟩ := hStepUnpack
      have hOneProps := analyzeOneLoop_props hv hwf hInit hsfr hr1 hrLt hStepSafe hParComp hOneLoop
      have hRef1 : ∀ k < (sc0 ++ [saNew]).length, ∃ sa, (sc0 ++ [saNew])[k]? = some sa ∧ sa.ref = k + 1 := by
        intro k hk; simp only [List.length_append, List.length_singleton] at hk
        by_cases hkl : k < sc0.length
        · rw [List.getElem?_append_left hkl]; exact hRef0 k hkl
        · have hkeq : k = sc0.length := by omega
          subst hkeq; exact ⟨saNew, by simp, by rw [hOneProps.1, hLen0]⟩
      refine ⟨by simp [hLen0], hRef1, fun sa hsa => ?_⟩
      rcases List.mem_append.mp hsa with hOld | hNew
      · exact hAll0 sa hOld
      · simp only [List.mem_singleton] at hNew; subst hNew
        refine ⟨hOneProps.1 ▸ hOneProps.2.2.2.2.2.2.2.1, fun hAncT => ?_, fun hParAncT => ?_⟩
        · rw [hOneProps.1] at hAncT
          have hParAncT : spec.loops.Ancestor par target :=
            (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl par)).trans hAncT
          exact analyzeOneLoop_bounds_mono hv hwf hExt hInit hsfr hEv hSound hAgree0 hReq
            hr1 hrLt hStepSafe (hStepsEval done.length (step, mw) hSanGet)
            (hAncBound r hr1 hAncT) hParComp (hParSubOfAnc hParAncT) hOneLoop
        · rw [hOneProps.1] at hParAncT
          exact analyzeOneLoop_loopBounds_eval hv hr1 hrLt hParComp (hParSubOfAnc hParAncT) hOneLoop
  obtain ⟨_, _, hAllF⟩ := hInv
  exact ⟨fun sa hsa hAnc => (hAllF sa hsa).2.1 hAnc, fun sa hsa hParAnc => (hAllF sa hsa).2.2 hParAnc⟩

/-- Certification of `buildBufferNodesAux` by structural induction over `bufs`. -/
theorem buildBufferNodesAux_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {rootBounds : List (Var × BoxExpr)} {scopes : List ScopeAnalysis}
    {elemSizes : List (Var × Expr)}
    (hv : ResolvedValid spec sched)
    (hScopeComplete : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
      ∃ box, (if r == 0 then getBoxAssoc rootBounds b.sym
              else (scopes.find? (fun sa => sa.ref == r)).bind (fun sa => getBoxAssoc sa.bounds b.sym)) = some box)
    (hElemProps : ∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.sym ∉ spec.outputs →
      b.constant.isNone = true →
      ∃ sz, elemSizes.find? (fun p => p.1 == b.sym) = some (b.sym, sz) ∧
        ExprSafe (OkVarAtScope spec sched san 0) sz ∧
        ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
          san.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
          evalPureInt fnEnv curEnv sz = evalPureInt fnEnv rootEnv b.elemSize) :
    ∀ {bufs : List BufferExpr} {nextId finalId : Nat} {nodes : List BufferNode},
      (∀ b ∈ bufs, b ∈ spec.buffers) →
      (bufs.map (·.sym)).Nodup →
      buildBufferNodesAux spec sched rootBounds scopes elemSizes nextId bufs = .ok (nodes, finalId) →
      nextId ≤ finalId ∧
      nodes.map (·.sym) = bufs.map (·.sym) ∧
      (nodes.filterMap (·.uncroppedSym)).Nodup ∧
      (∀ n ∈ nodes, ∀ u, n.uncroppedSym = some u → nextId ≤ u.id ∧ u.id < finalId) ∧
      (∀ b ∈ bufs, ∃ n, nodes.find? (fun x => x.sym == b.sym) = some n ∧
        n.sym = b.sym ∧ n.expr = b ∧
        n.isInput = (b.sym ∈ spec.inputs) ∧
        n.isOutput = (b.sym ∈ spec.outputs) ∧
        n.isConstant = b.constant.isSome ∧
        n.storeAt = sched.storeAt b.sym ∧
        (if n.storeAt == 0 then getBoxAssoc rootBounds b.sym
         else (scopes.find? (fun sa => sa.ref == n.storeAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym)) = some n.allocBounds ∧
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → ExprSafe (OkVarAtScope spec sched san 0) n.elemSize) ∧
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
          ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
            san.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
            evalPureInt fnEnv curEnv n.elemSize = evalPureInt fnEnv rootEnv b.elemSize) ∧
        (n.needsUncropped = true ↔
          b.sym ∉ spec.inputs ∧ b.sym ∉ spec.outputs ∧ b.constant.isNone = true ∧
          ∃ f, spec.findProducer? b.sym = some f ∧ sched.computeAt f.id ≠ n.storeAt) ∧
        n.uncroppedSym.isSome = n.needsUncropped)
  | [], nextId, finalId, nodes, _, _, h => by
    simp only [buildBufferNodesAux, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨Nat.le_refl _, rfl, List.nodup_nil, by simp, by simp⟩
  | b :: rest, nextId, finalId, nodes, hBufs, hNd, h => by
    simp only [List.map_cons, List.nodup_cons] at hNd
    obtain ⟨hNotInRest, hNdRest⟩ := hNd
    have hbMem : b ∈ spec.buffers := hBufs b List.mem_cons_self
    unfold buildBufferNodesAux at h
    simp only [bind, Except.bind] at h
    set isIn := decide (b.sym ∈ spec.inputs)
    set isOut := decide (b.sym ∈ spec.outputs)
    set isConst := b.constant.isSome
    set sAt := sched.storeAt b.sym
    set elemSz : Expr :=
      match b.constant with
      | some cb => .const cb.elemSize
      | none => match elemSizes.find? (fun p => p.1 == b.sym) with | some (_, e) => e | none => b.elemSize
    set needsUnc := if (isIn || isOut || isConst) then false
      else match spec.findProducer? b.sym with | some f => sched.computeAt f.id != sAt | none => false
    set nextId' := if needsUnc then nextId + 1 else nextId
    set uncSym? : Option Var := if needsUnc then some ⟨nextId⟩ else none
    have hAllocStep : ∃ allocB restNodes,
        (if sAt == 0 then getBoxAssoc rootBounds b.sym
         else (scopes.find? (fun sa => sa.ref == sAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym)) = some allocB ∧
        buildBufferNodesAux spec sched rootBounds scopes elemSizes nextId' rest = .ok (restNodes, finalId) ∧
        nodes = { sym := b.sym, expr := b, elemSize := elemSz,
                  isInput := isIn, isOutput := isOut, isConstant := isConst,
                  storeAt := sAt, allocBounds := allocB,
                  needsUncropped := needsUnc, uncroppedSym := uncSym? } :: restNodes := by
      have hPairEq : (if needsUnc = true then (some (⟨nextId⟩ : Var), nextId + 1) else (none, nextId)) = (uncSym?, nextId') := by
        cases hnu : needsUnc <;> simp [uncSym?, nextId', hnu]
      by_cases hs0 : sAt = 0
      · simp only [hs0, beq_self_eq_true, ↓reduceIte] at h ⊢
        cases hg : getBoxAssoc rootBounds b.sym with
        | none => simp [hg] at h
        | some rb =>
          simp only [hg] at h
          rw [hPairEq] at h
          cases hRec : buildBufferNodesAux spec sched rootBounds scopes elemSizes nextId' rest with
          | error _ => simp [hRec] at h
          | ok pRest =>
            rcases pRest with ⟨restNodes, finalId'⟩
            simp only [hRec, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨hN, hF⟩; subst hF
            exact ⟨rb, restNodes, rfl, rfl, by simpa [hs0] using hN.symm⟩
      · have hsne : (sAt == 0) = false := beq_false_of_ne hs0
        simp only [hsne, Bool.false_eq_true, ↓reduceIte] at h ⊢
        cases hg : (scopes.find? (fun sa => sa.ref == sAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym) with
        | none => simp [hg] at h
        | some sb =>
          simp only [hg] at h
          rw [hPairEq] at h
          cases hRec : buildBufferNodesAux spec sched rootBounds scopes elemSizes nextId' rest with
          | error _ => simp [hRec] at h
          | ok pRest =>
            rcases pRest with ⟨restNodes, finalId'⟩
            simp only [hRec, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨hN, hF⟩; subst hF
            exact ⟨sb, restNodes, rfl, rfl, hN.symm⟩
    obtain ⟨allocB, restNodes, hAllocEq, hRec, rfl⟩ := hAllocStep
    have hLeStep : nextId ≤ nextId' := by dsimp [nextId']; split <;> omega
    obtain ⟨hLeR, hMapR, hUncNdR, hUncRangeR, hNodesR⟩ :=
      buildBufferNodesAux_props hv hScopeComplete hElemProps
        (fun x hx => hBufs x (List.mem_cons_of_mem _ hx)) hNdRest hRec
    let nd : BufferNode :=
      { sym := b.sym, expr := b, elemSize := elemSz,
        isInput := isIn, isOutput := isOut, isConstant := isConst,
        storeAt := sAt, allocBounds := allocB,
        needsUncropped := needsUnc, uncroppedSym := uncSym? }
    have hUncNd : ((nd :: restNodes).filterMap (·.uncroppedSym)).Nodup := by
      cases hnu : needsUnc with
      | false => simpa [nd, uncSym?, hnu] using hUncNdR
      | true =>
        simp only [List.filterMap_cons, nd, uncSym?, hnu, ↓reduceIte, List.nodup_cons]
        refine ⟨fun hmem => ?_, hUncNdR⟩
        obtain ⟨n', hn', hu'⟩ := List.mem_filterMap.mp hmem
        have hge := (hUncRangeR n' hn' ⟨nextId⟩ hu').1
        dsimp [nextId'] at hge; rw [hnu] at hge; simp at hge
    refine ⟨Nat.le_trans hLeStep hLeR, by simp [hMapR], hUncNd, ?_, ?_⟩
    · intro n hn u hu
      rcases List.mem_cons.mp hn with rfl | hnr
      · dsimp only [uncSym?] at hu
        cases hnu : needsUnc with
        | false => simp [hnu] at hu
        | true =>
          simp only [hnu, ↓reduceIte, Option.some.injEq] at hu; subst hu
          dsimp [nextId'] at hLeR; rw [hnu] at hLeR; simp only [↓reduceIte] at hLeR
          exact ⟨Nat.le_refl _, hLeR⟩
      · obtain ⟨h1, h2⟩ := hUncRangeR n hnr u hu
        exact ⟨Nat.le_trans hLeStep h1, h2⟩
    · intro x hx
      rcases List.mem_cons.mp hx with hxb | hxr
      · subst x
        refine ⟨nd, by simp [nd], rfl, rfl, decide_eq_true_eq, decide_eq_true_eq, rfl, rfl, hAllocEq, ?_, ?_, ?_, ?_⟩
        · intro hni hno
          dsimp only [nd]
          cases hcb : b.constant with
          | some cb => simp [elemSz, hcb]; exact exprSafe_const _ _
          | none =>
            obtain ⟨sz, hFindSz, hSzSafe, _⟩ := hElemProps b hbMem hni hno (by simp [hcb])
            simp [elemSz, hcb, hFindSz, hSzSafe]
        · intro hni hno hnc fnEnv rootEnv sanEnv curEnv hSound
          dsimp only [nd]
          cases hcb : b.constant with
          | some cb => simp [hcb] at hnc
          | none =>
            obtain ⟨sz, hFindSz, _, hSzEv⟩ := hElemProps b hbMem hni hno hnc
            simp only [elemSz, hcb, hFindSz]
            exact hSzEv hSound
        · dsimp only [nd]
          constructor
          · intro hnu
            have hFlagF : (isIn || isOut || isConst) = false := by
              cases hf : (isIn || isOut || isConst) with
              | false => rfl
              | true => simp [needsUnc, hf] at hnu
            have hni : b.sym ∉ spec.inputs := by intro hi; simp [isIn, hi] at hFlagF
            have hno : b.sym ∉ spec.outputs := by intro ho; simp [isOut, ho] at hFlagF
            have hnc : b.constant.isNone = true := by
              cases hcb : b.constant with | none => rfl | some _ => simp [isConst, hcb] at hFlagF
            simp only [needsUnc, hFlagF, Bool.false_eq_true, ↓reduceIte] at hnu
            cases hfp : spec.findProducer? b.sym with
            | none => simp [hfp] at hnu
            | some f =>
              simp only [hfp, bne_iff_ne, ne_eq] at hnu
              exact ⟨hni, hno, hnc, f, rfl, hnu⟩
          · rintro ⟨hni, hno, hnc, f, hfp, hne⟩
            have hFlagF : (isIn || isOut || isConst) = false := by
              cases hcb : b.constant with | some _ => simp [hcb] at hnc | none => simp [isIn, isOut, isConst, hni, hno, hcb]
            simp [needsUnc, hFlagF, hfp, hne]
        · dsimp only [nd]
          cases hnu : needsUnc <;> simp [uncSym?, hnu]
      · obtain ⟨n, hFindN, restP⟩ := hNodesR x hxr
        have hne : (b.sym == x.sym) = false := beq_false_of_ne fun heq =>
          hNotInRest (List.mem_map.mpr ⟨x, hxr, heq.symm⟩)
        exact ⟨n, by simp [hne, hFindN], restP⟩

/-! ### Top-Level Stage 2 Theorems (`analyzePipeline_valid` & `analyze_mono_reqBox`) -/

/-- **Top-Level Stage 2 Soundness**: whenever `analyzePipeline spec sched = .ok ap` on a
    Stage-1-valid schedule, `ap` satisfies the complete `AnalyzedValid spec ap` invariant bundle. -/
theorem analyzePipeline_valid {spec : PipelineSpec} {sched : ResolvedSchedule} {ap : AnalyzedPipeline}
    (hv : ResolvedValid spec sched)
    (hRun : analyzePipeline spec sched = .ok ap) :
    AnalyzedValid spec ap := by
  have hOutsNodup : spec.outputs.Nodup := (List.nodup_append.mp hv.ext_nodup).2.1
  unfold analyzePipeline at hRun
  simp only [bind, Except.bind] at hRun
  set extSyms := spec.inputs ++ spec.outputs
  set bufSyms := spec.buffers.map (·.sym)
  set san0 := Sanitizer.init extSyms sched.nextVarId
  have hwf0 : san0.WellFormed := Sanitizer.init_wellFormed fun v hvExt => by
    rw [hv.nextVarId_eq]; unfold LoopNest.size
    rcases List.mem_append.mp hvExt with hIn | hOut
    · have := mem_inputs_le_specMaxVarId hIn; omega
    · have := mem_outputs_le_specMaxVarId hOut; omega
  cases hExtOut : sanitizeExtOutputBoxes spec san0 spec.outputs with | error _ => simp [hExtOut] at hRun | ok p1 =>
  rcases p1 with ⟨extOutBoxes, san1⟩; simp only [hExtOut] at hRun
  cases hSanFs : sanitizeFuncs spec san1 spec.funcs with | error _ => simp [hSanFs] at hRun | ok p2 =>
  rcases p2 with ⟨rawSanFuncs, sanCur⟩; simp only [hSanFs] at hRun
  cases hSanLoops : sanitizeLoopNodes sanCur spec.loops.loops with | error _ => simp [hSanLoops] at hRun | ok p3 =>
  rcases p3 with ⟨sanLoops, san2⟩; simp only [hSanLoops] at hRun
  cases hIntSz : sanitizeInternalElemSizes spec san2 spec.buffers with | error _ => simp [hIntSz] at hRun | ok p4 =>
  rcases p4 with ⟨intElemSizes, san3⟩; simp only [hIntSz] at hRun
  by_cases hTotBad : (!san3.replacements.all (fun (_, rhs) => isTotalSanReplacement extSyms rhs)) = true
  · simp [hTotBad] at hRun
  · simp only [hTotBad, Bool.false_eq_true, ↓reduceIte] at hRun
    have hTotalAll : san3.replacements.all (fun (_, rhs) => isTotalSanReplacement extSyms rhs) = true := by
      cases h0 : san3.replacements.all (fun (_, rhs) => isTotalSanReplacement extSyms rhs) with
      | true => rfl | false => simp [h0] at hTotBad
    set noBufOk :=
      rawSanFuncs.all (fun sf =>
        sf.inputs.all (fun sinp =>
          boxHasNoBufSyms bufSyms sinp.bounds &&
          boxHasNoBufSyms bufSyms sinp.inputCrop &&
          boxHasNoBufSyms bufSyms sinp.outputCrop &&
          optExprListHasNoBufSyms bufSyms sinp.outputSlice) &&
        exprListHasNoBufSyms bufSyms sf.scalars) &&
      sanLoops.all (fun (st, mw) => exprHasNoBufSyms bufSyms st && exprHasNoBufSyms bufSyms mw) &&
      intElemSizes.all (fun (_, sz) => exprHasNoBufSyms bufSyms sz)
    cases hNoBufTrue : noBufOk with
    | false => simp [hNoBufTrue] at hRun
    | true =>
      simp only [hNoBufTrue, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hRun
      rcases hHoist : allocateHoistedScalars san3.nextVarId rawSanFuncs with ⟨sanFuncs, hoistedScalars, nextId1⟩
      have hHoistProps := allocateHoistedScalars_props san3.nextVarId rawSanFuncs
      rw [hHoist] at hHoistProps
      dsimp only at hHoistProps
      obtain ⟨hNext1Le, hLenHoist, hHoistNd, hHoistRange, hHoistGet⟩ := hHoistProps
      simp only [hHoist] at hRun
      cases hRoot : computeRootBounds spec sched sanFuncs extOutBoxes with | error _ => simp [hRoot] at hRun | ok pR =>
      rcases pR with ⟨rootBounds, rootReqBounds⟩; simp only [hRoot] at hRun
      cases hLoops : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops with | error _ => simp [hLoops] at hRun | ok scopes =>
      simp only [hLoops] at hRun
      cases hNodes : buildBufferNodes spec sched rootBounds scopes intElemSizes nextId1 with | error _ => simp [hNodes] at hRun | ok pN =>
      rcases pN with ⟨nodes, nextId2⟩
      simp only [hNodes, Except.ok.injEq] at hRun; subst hRun
      -- Gather all Section 1 properties
      obtain ⟨hwf1, hExt01, hExtOutMap, hExtOutP⟩ :=
        sanitizeExtOutputBoxes_props hv hwf0 rfl rfl (fun _ h => h) hOutsNodup hExtOut
      have hInit1 : san1.initVarId = sched.nextVarId := hExt01.init_eq
      have hExtSym1 : san1.externalSyms = extSyms := hExt01.ext_eq
      obtain ⟨hwfCur, hExt1C, hLenRawFs, hMapRawFs, hRawFsP⟩ :=
        sanitizeFuncs_props hv hwf1 hInit1 (fun _ h => h) hSanFs
      have hInitC : sanCur.initVarId = sched.nextVarId := hExt1C.init_eq.trans hInit1
      obtain ⟨hwf2, hExtC2, hLenLoops, hLoopsP⟩ :=
        sanitizeLoopNodes_props hv hwfCur hInitC (fun _ h => h) hSanLoops
      have hInit2 : san2.initVarId = sched.nextVarId := hExtC2.init_eq.trans hInitC
      obtain ⟨hwf3, hExt23, _, _, hIntSzP⟩ :=
        sanitizeInternalElemSizes_props hv hwf2 hInit2 (fun _ h => h) hv.buf_syms_nodup hIntSz
      have hExt13 : san1.Extends san3 := hExt1C.trans (hExtC2.trans hExt23)
      have hExtC3 : sanCur.Extends san3 := hExtC2.trans hExt23
      have hInit3 : san3.initVarId = sched.nextVarId := hExt23.init_eq.trans hInit2
      have hExtSym3 : san3.externalSyms = extSyms := hExt13.ext_eq.trans hExtSym1
      -- Helper: lift sanitizer var property + `v ∉ bufSyms` to `OkVarAtScope spec sched san3 0 v`!
      have mkOk0 : ∀ v, v.id < san3.nextVarId → v ∉ bufSyms →
          (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san3.replacements) →
          OkVarAtScope spec sched san3 0 v := by
        intro v hLt hNb hSrc
        refine ⟨hLt, hNb, ?_⟩
        rcases hSrc with hBase | ⟨rhs, hr⟩
        · exact Or.inl hBase
        · exact Or.inr (Or.inr (hInit3 ▸ (hwf3.repl_bounds (v, rhs) hr).1))
      -- Split `noBufOk`
      have hNoBufParts :
          (rawSanFuncs.all fun sf =>
            sf.inputs.all (fun sinp =>
              boxHasNoBufSyms bufSyms sinp.bounds &&
              boxHasNoBufSyms bufSyms sinp.inputCrop &&
              boxHasNoBufSyms bufSyms sinp.outputCrop &&
              optExprListHasNoBufSyms bufSyms sinp.outputSlice) &&
            exprListHasNoBufSyms bufSyms sf.scalars) = true ∧
          (sanLoops.all fun (st, mw) => exprHasNoBufSyms bufSyms st && exprHasNoBufSyms bufSyms mw) = true ∧
          (intElemSizes.all fun (_, sz) => exprHasNoBufSyms bufSyms sz) = true := by
        simp only [noBufOk, Bool.and_eq_true] at hNoBufTrue
        exact ⟨hNoBufTrue.1.1, hNoBufTrue.1.2, hNoBufTrue.2⟩
      -- Map `sanFuncs` orig IDs = `spec.funcs` IDs (for `sanFuncs_nodup` & `sanFuncs_complete`)
      have hSanFuncsMapId : sanFuncs.map (fun sf => sf.orig.id) = spec.funcs.map (·.id) := by
        apply List.ext_getElem
        · simp [hLenHoist, hLenRawFs]
        · intro i h1 h2
          have hiS : i < sanFuncs.length := by simpa using h1
          have hiR : i < rawSanFuncs.length := by omega
          have hiF : i < spec.funcs.length := by omega
          obtain ⟨hOrigH, _⟩ := hHoistGet i sanFuncs[i] rawSanFuncs[i]
            (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiR)
          obtain ⟨hOrigR, _⟩ := hRawFsP i rawSanFuncs[i] spec.funcs[i]
            (List.getElem?_eq_getElem hiR) (List.getElem?_eq_getElem hiF)
          simp [hOrigH, hOrigR]
      have hSanFuncsNodup : (sanFuncs.map (fun sf => sf.orig.id)).Nodup := by
        rw [hSanFuncsMapId]; exact hv.func_ids_nodup
      have hSanFuncsComplete : ∀ f ∈ spec.funcs, ∃ sf, sanFuncs.find? (fun x => x.orig.id == f.id) = some sf ∧ sf.orig = f := by
        intro f hf
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hf
        have hiS : i < sanFuncs.length := by omega
        have hiR : i < rawSanFuncs.length := by omega
        obtain ⟨hOrigH, _⟩ := hHoistGet i sanFuncs[i] rawSanFuncs[i]
          (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiR)
        obtain ⟨hOrigR, _⟩ := hRawFsP i rawSanFuncs[i] f
          (List.getElem?_eq_getElem hiR) (by rw [List.getElem?_eq_getElem hi, hgi])
        have hEqOrig : sanFuncs[i].orig = f := hOrigH.trans hOrigR
        refine ⟨sanFuncs[i], ?_, hEqOrig⟩
        cases hfind : sanFuncs.find? (fun x => x.orig.id == f.id) with
        | none =>
          have := List.find?_eq_none.mp hfind sanFuncs[i] (List.getElem_mem hiS)
          simp [hEqOrig] at this
        | some sf' =>
          have hmem' := List.mem_of_find?_eq_some hfind
          have hp' := List.find?_some hfind
          have hid' : sf'.orig.id = f.id := beq_iff_eq.mp hp'
          obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmem'
          have hij : i = j := by
            by_contra hne
            have hpair := List.pairwise_iff_getElem.mp hSanFuncsNodup
            have hm1 : (sanFuncs.map (fun x => x.orig.id))[i]'(by simp [hiS]) = f.id := by simp [hEqOrig]
            have hm2 : (sanFuncs.map (fun x => x.orig.id))[j]'(by simp [hj]) = f.id := by simp [hgj, hid']
            rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
            · exact hpair i j (by simp [hiS]) (by simp [hj]) hlt (hm1.trans hm2.symm)
            · exact hpair j i (by simp [hj]) (by simp [hiS]) hgt (hm2.trans hm1.symm)
          subst hij; rw [hgj]
      -- Full per-func properties (used both for `SanFuncsReady` and `AnalyzedValid.sanFuncs_props`)
      have hSanFuncsAllProps : ∀ sf ∈ sanFuncs,
          sf.orig ∈ spec.funcs ∧
          sf.inputs.length = sf.orig.inputs.length ∧
          (∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
            sf.inputs[i]? = some sinp → sf.orig.inputs[i]? = some inp →
            sinp.orig = inp ∧
            sinp.bounds.length = inp.bounds.length ∧
            sinp.inputCrop.length = inp.inputCrop.length ∧
            sinp.outputCrop.length = inp.outputCrop.length ∧
            sinp.outputSlice.length = inp.outputSlice.length ∧
            (∀ (d : Nat), (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome) ∧
            BoxSafe (OkVarAtScope spec sched san3 0) sinp.inputCrop ∧
            BoxSafe (OkVarAtScope spec sched san3 0) sinp.outputCrop ∧
            (isPureExprOptList sinp.outputSlice = true ∧ exprHasNoBufFieldOptList sinp.outputSlice = true ∧
              ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → OkVarAtScope spec sched san3 0 v) ∧
            (∀ iv ∈ sinp.bounds,
              (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
                ∀ v, exprMentionsVar v e = true → OkVarAtScope spec sched san3 0 v) ∧
              (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
                ∀ v, exprMentionsVar v e = true → OkVarAtScope spec sched san3 0 v)) ∧
            (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
              san3.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
              evalPureBox fnEnv curEnv sinp.bounds = evalPureBox fnEnv rootEnv inp.bounds) ∧
            (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
              san3.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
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
            (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {dimBounds : Var → Option Interval},
              san3.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
              (∀ v, (dimBounds v).isSome = true →
                v ∈ ((sf.orig.outputs.head?.map (·.dims)).getD []) ∧
                v.id < san3.initVarId ∧ v ∉ san3.externalSyms) →
              ∀ (d : Nat) (ivS ivO : IntervalExpr),
                sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
                evalIntervalBounds fnEnv curEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO)) ∧
          (∀ e ∈ sf.scalars, ExprSafe (OkVarAtScope spec sched san3 0) e) ∧
          (∀ opId origScalars attrs, sf.orig.kind = .call opId origScalars attrs →
            sf.scalars.length = origScalars.length ∧
            sf.scalarVars.length = origScalars.length ∧
            (∀ p ∈ sf.scalarVars, p ∈ hoistedScalars) ∧
            (∀ (k : Nat) (p : Var × Expr) (es : Expr),
              sf.scalarVars[k]? = some p → sf.scalars[k]? = some es → p.2 = es) ∧
            (∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
              san3.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
              sf.scalars.mapM (evalPureInt fnEnv curEnv) = origScalars.mapM (evalPureInt fnEnv rootEnv))) ∧
          (∀ copyOp isPadded, sf.orig.kind = .copy copyOp isPadded →
            (∀ sinp ∈ sf.inputs, ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e ∧ isCopyPointExpr e = true) ∧
            (isPadded = true →
              ∃ srcInp padInp sb, sf.inputs = [srcInp, padInp] ∧
                spec.findBuffer? srcInp.orig.buffer = some sb ∧
                srcInp.bounds.length = sb.dims.length) ∧
            (isPadded = false → ∀ o db, sf.orig.outputs = [o] → o.buffer ∈ spec.outputs →
              spec.findBuffer? o.buffer = some db →
              (∀ sinp ∈ sf.inputs, ∀ ib, spec.findBuffer? sinp.orig.buffer = some ib →
                sinp.bounds.length = ib.dims.length) ∧
              ∃ cov, sf.extCover? = some cov ∧
                classifyExtOutputCopy o db.dims.length (sf.inputs.map SanitizedFuncInput.toFuncInput) = some cov)) := by
        intro sf hsf
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hsf
        have hjR : j < rawSanFuncs.length := by omega
        have hjF : j < spec.funcs.length := by omega
        obtain ⟨hOrigH, hInpsH, hScH, hCovH, hCallH⟩ := hHoistGet j sf rawSanFuncs[j]
          (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjR)
        obtain ⟨hOrigR, hLenI, hInpsR, hScR, hCallR, hCopyR⟩ := hRawFsP j rawSanFuncs[j] spec.funcs[j]
          (List.getElem?_eq_getElem hjR) (List.getElem?_eq_getElem hjF)
        have hNoBufSf := List.all_eq_true.mp hNoBufParts.1 rawSanFuncs[j] (List.getElem_mem hjR)
        simp only [Bool.and_eq_true] at hNoBufSf
        have hOrigEq : sf.orig = spec.funcs[j] := hOrigH.trans hOrigR
        refine ⟨hOrigEq ▸ List.getElem_mem hjF, by rw [hInpsH, hOrigEq]; exact hLenI, ?_, ?_, ?_, ?_⟩
        · intro i sinp inp hgi hgo
          rw [hInpsH] at hgi; rw [hOrigEq] at hgo
          obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13⟩ := hInpsR i sinp inp hgi hgo
          have hNoBufInp := List.all_eq_true.mp hNoBufSf.1 sinp (List.mem_of_getElem? hgi)
          simp only [Bool.and_eq_true] at hNoBufInp
          refine ⟨p1, p2, p3, p4, p5, p6, ?_, ?_, ?_, ?_,
            fun hS => p11 hExtC3 (by simpa [hOrigEq] using hS),
            fun hS => p12 hExtC3 hS,
            fun hS hDim => p13 hExtC3 (by simpa [hOrigEq] using hS) (fun v hv' => by
              obtain ⟨a, b, c⟩ := hDim v hv'
              exact ⟨by simpa [hOrigEq] using a, by rw [hInit1, ← hInit3]; exact b, by rw [hExtSym1, ← hExtSym3]; exact c⟩)⟩
          · intro iv hiv
            obtain ⟨a, b⟩ := p8 iv hiv
            obtain ⟨na, nb⟩ := boxHasNoBufSyms_imp hNoBufInp.1.1.2 iv hiv
            exact ⟨fun e he => let ⟨hp, hnb, hvs⟩ := a e he; ⟨hp, hnb, fun v hvm =>
                let ⟨hLt, _, hSrc⟩ := hvs v hvm
                mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le) (na e he hnb v hvm)
                  (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)⟩,
              fun e he => let ⟨hp, hnb, hvs⟩ := b e he; ⟨hp, hnb, fun v hvm =>
                let ⟨hLt, _, hSrc⟩ := hvs v hvm
                mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le) (nb e he hnb v hvm)
                  (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)⟩⟩
          · intro iv hiv
            obtain ⟨a, b⟩ := p9 iv hiv
            obtain ⟨na, nb⟩ := boxHasNoBufSyms_imp hNoBufInp.1.2 iv hiv
            exact ⟨fun e he => let ⟨hp, hnb, hvs⟩ := a e he; ⟨hp, hnb, fun v hvm =>
                let ⟨hLt, _, hSrc⟩ := hvs v hvm
                mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le) (na e he hnb v hvm)
                  (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)⟩,
              fun e he => let ⟨hp, hnb, hvs⟩ := b e he; ⟨hp, hnb, fun v hvm =>
                let ⟨hLt, _, hSrc⟩ := hvs v hvm
                mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le) (nb e he hnb v hvm)
                  (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)⟩⟩
          · obtain ⟨hp, hnb, hvs⟩ := p10
            exact ⟨hp, hnb, fun v hvm =>
              let ⟨hLt, _, hSrc⟩ := hvs v hvm
              mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le)
                (optExprListHasNoBufSyms_imp hnb hNoBufInp.2 hvm)
                (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)⟩
          · intro iv hiv
            obtain ⟨a, b⟩ := p7 iv hiv
            obtain ⟨na, nb⟩ := boxHasNoBufSyms_imp hNoBufInp.1.1.1 iv hiv
            exact ⟨fun e he => let ⟨hp, hnb, hvs⟩ := a e he; ⟨hp, hnb, fun v hvm =>
                let ⟨hLt, _, hSrc⟩ := hvs v hvm
                mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le) (na e he hnb v hvm)
                  (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)⟩,
              fun e he => let ⟨hp, hnb, hvs⟩ := b e he; ⟨hp, hnb, fun v hvm =>
                let ⟨hLt, _, hSrc⟩ := hvs v hvm
                mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le) (nb e he hnb v hvm)
                  (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)⟩⟩
        · intro e he
          rw [hScH] at he
          obtain ⟨hpL, hnbL, hvsL⟩ := hScR
          have hPureE : isPureExpr e = true := by
            have hAux : ∀ xs : List Expr, e ∈ xs → isPureExprList xs = true → isPureExpr e = true := by
              intro xs; induction xs with
              | nil => intro h _; simp at h
              | cons x xs ih =>
                intro h hp; simp only [isPureExprList, Bool.and_eq_true] at hp
                rcases List.mem_cons.mp h with rfl | hr
                · exact hp.1
                · exact ih hr hp.2
            exact hAux _ he hpL
          have hNbE : exprHasNoBufField e = true := by
            have hAux : ∀ xs : List Expr, e ∈ xs → exprHasNoBufFieldList xs = true → exprHasNoBufField e = true := by
              intro xs; induction xs with
              | nil => intro h _; simp at h
              | cons x xs ih =>
                intro h hnb; simp only [exprHasNoBufFieldList, Bool.and_eq_true] at hnb
                rcases List.mem_cons.mp h with rfl | hr
                · exact hnb.1
                · exact ih hr hnb.2
            exact hAux _ he hnbL
          refine ⟨hPureE, hNbE, fun v hvm => ?_⟩
          have hvmL : exprMentionsVarList v rawSanFuncs[j].scalars = true := by
            have hAux : ∀ xs : List Expr, e ∈ xs → exprMentionsVarList v xs = true := by
              intro xs; induction xs with
              | nil => intro h; simp at h
              | cons x xs ih =>
                intro h
                rcases List.mem_cons.mp h with rfl | hr
                · simp [exprMentionsVarList, hvm]
                · simp [exprMentionsVarList, ih hr]
            exact hAux _ he
          obtain ⟨hLt, _, hSrc⟩ := hvsL v hvmL
          exact mkOk0 v (Nat.lt_of_lt_of_le hLt hExtC3.next_le)
            (exprListHasNoBufSyms_imp hnbL hNoBufSf.2 hvmL)
            (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExtC3.repl_sub _ hr⟩)
        · intro opId origScalars attrs hck
          have hckR : rawSanFuncs[j].orig.kind = .call opId origScalars attrs := hOrigH ▸ hck
          obtain ⟨hLenC, hEvC⟩ := hCallR opId origScalars attrs (hOrigR ▸ hckR)
          obtain ⟨hLenSV, hMemSV, hGetSV⟩ := hCallH opId origScalars attrs hckR
          refine ⟨by rw [hScH]; exact hLenC, by rw [hLenSV]; exact hLenC, hMemSV,
            fun k p es hgp hge => hGetSV k p es hgp (hScH ▸ hge),
            fun hS => by rw [hScH]; exact hEvC hExtC3 hS⟩
        · intro copyOp isPadded hck
          obtain ⟨h1, h2, h3⟩ := hCopyR copyOp isPadded (hOrigEq ▸ hck)
          refine ⟨by rw [hInpsH]; exact h1, by rw [hInpsH]; exact h2, fun hF o db ho hoOut hdb => ?_⟩
          rw [hOrigEq] at ho
          obtain ⟨hRankS, cov, hCov, hCls⟩ := h3 hF o db ho hoOut hdb
          exact ⟨by rw [hInpsH]; exact hRankS, cov, hCovH.trans hCov, by rw [hInpsH]; exact hCls⟩
      -- Build `SanFuncsReady`
      have hsfr : SanFuncsReady spec sched san3 sanFuncs :=
        { nodup := hSanFuncsNodup
          complete := hSanFuncsComplete
          mem_spec := fun sf hsf => (hSanFuncsAllProps sf hsf).1
          inputs_len := fun sf hsf => (hSanFuncsAllProps sf hsf).2.1
          inputs_safe := fun sf hsf i sinp inp hgi hgo => by
            obtain ⟨p1, p2, p3, _, p5, p6, p7, _, _, p10, _⟩ := (hSanFuncsAllProps sf hsf).2.2.1 i sinp inp hgi hgo
            exact ⟨p1, p2, p3, p5, p6, p7, p10⟩ }
      -- Certify `computeRootBounds`
      have hConstRank : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → b.dims.length = cb.dims.length := by
        intro b hb cb hcb
        have hNotIn : b.sym ∉ spec.inputs := fun hi => by
          obtain ⟨b', hfb', hnc', _⟩ := hv.inputs_valid b.sym hi
          have hbEq : b' = b := Option.some.inj (hfb'.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
          subst hbEq; simp [hcb] at hnc'
        have hNotOut : b.sym ∉ spec.outputs := fun ho => by
          obtain ⟨b', hfb', hnc', _⟩ := hv.outputs_valid b.sym ho
          have hbEq : b' = b := Option.some.inj (hfb'.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
          subst hbEq; simp [hcb] at hnc'
        exact (hIntSzP b hb hNotIn hNotOut).1 cb hcb
      obtain ⟨hR_extOut, hR_const, hR_complete, hR_req, hR_uncon, hR_covers⟩ :=
        computeRootBounds_props hv hsfr hExtOutMap (fun v box hmem => by
          obtain ⟨b, hfb, hlen, hbnd, hsf, _⟩ := hExtOutP v box hmem
          exact ⟨b, hfb, hlen, hbnd, hsf san3 hExt13 hwf3⟩) hConstRank hRoot
      -- Certify `sanLoops` safety
      have hLoopsSafe : ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode),
          sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
          ExprSafe (OkVarAtScope spec sched san3 0) p.1 ∧
          ExprSafe (OkVarAtScope spec sched san3 0) p.2 := by
        intro i p node hgp hgn
        obtain ⟨⟨hp1, hnb1, hvs1⟩, ⟨hp2, hnb2, hvs2⟩, _⟩ := hLoopsP i p node hgp hgn
        have hnbPair := List.all_eq_true.mp hNoBufParts.2.1 p (List.mem_of_getElem? hgp)
        simp only [Bool.and_eq_true] at hnbPair
        exact ⟨⟨hp1, hnb1, fun v hvm =>
            let ⟨hLt, _, hSrc⟩ := hvs1 v hvm
            mkOk0 v (Nat.lt_of_lt_of_le hLt hExt23.next_le)
              (exprHasNoBufSyms_imp hnb1 hnbPair.1 hvm)
              (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExt23.repl_sub _ hr⟩)⟩,
          ⟨hp2, hnb2, fun v hvm =>
            let ⟨hLt, _, hSrc⟩ := hvs2 v hvm
            mkOk0 v (Nat.lt_of_lt_of_le hLt hExt23.next_le)
              (exprHasNoBufSyms_imp hnb2 hnbPair.2 hvm)
              (hSrc.imp id fun ⟨r, hr⟩ => ⟨r, hExt23.repl_sub _ hr⟩)⟩⟩
      -- Certify `analyzeAllLoops`
      obtain ⟨hScLen, hScRef, hScAll⟩ :=
        analyzeAllLoops_props hv hwf3 hInit3 hsfr hLenLoops hLoopsSafe hR_complete hLoops
      -- Certify `buildBufferNodes`
      have hScopeCompAll : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
          ∃ box, (if r == 0 then getBoxAssoc rootBounds b.sym
                  else (scopes.find? (fun sa => sa.ref == r)).bind (fun sa => getBoxAssoc sa.bounds b.sym)) = some box := by
        intro r hr b hb
        by_cases hr0 : r = 0
        · simp only [hr0, beq_self_eq_true, ↓reduceIte]
          obtain ⟨box, hbox, _⟩ := hR_complete b hb; exact ⟨box, hbox⟩
        · have hrne : (r == 0) = false := beq_false_of_ne hr0
          simp only [hrne, Bool.false_eq_true, ↓reduceIte]
          obtain ⟨sa, _, _, hFind, _, _, _, _, _, _, _, _, hComp, _⟩ := hScAll r (Nat.pos_of_ne_zero hr0) hr
          obtain ⟨box, hbox, _⟩ := hComp b hb
          exact ⟨box, by simp [hFind, hbox]⟩
      have hElemProps : ∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.sym ∉ spec.outputs →
          b.constant.isNone = true →
          ∃ sz, intElemSizes.find? (fun p => p.1 == b.sym) = some (b.sym, sz) ∧
            ExprSafe (OkVarAtScope spec sched san3 0) sz ∧
            ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
              san3.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
              evalPureInt fnEnv curEnv sz = evalPureInt fnEnv rootEnv b.elemSize := by
        intro b hb hni hno hnc
        obtain ⟨sz, hFindSz, hp, hnb, hvs, hEv⟩ := (hIntSzP b hb hni hno).2 hnc
        have hNoBufSz := List.all_eq_true.mp hNoBufParts.2.2 (b.sym, sz) (List.mem_of_find?_eq_some hFindSz)
        refine ⟨sz, hFindSz, ⟨hp, hnb, fun v hvm => ?_⟩, fun hS => hEv (Sanitizer.Extends.refl _) hS⟩
        obtain ⟨hLt, _, hSrc⟩ := hvs v hvm
        exact mkOk0 v hLt
          (exprHasNoBufSyms_imp hnb hNoBufSz hvm) hSrc
      obtain ⟨hNext2Le, hNodesMap, hUncNd, hUncRange, hNodesComp⟩ :=
        buildBufferNodesAux_props hv hScopeCompAll hElemProps (fun _ h => h) hv.buf_syms_nodup hNodes
      -- Assemble `AnalyzedValid spec ap`!
      refine
        { spec_eq := rfl
          resolved_valid := hv
          san_wf := hwf3
          san_ext := hExtSym3
          san_init := hInit3
          san_next_le := Nat.le_trans hNext1Le hNext2Le
          san_total := fun p hp => by
            have := List.all_eq_true.mp hTotalAll p hp; simpa [hExtSym3] using this
          hoisted_ids_nodup := hHoistNd
          hoisted_ids_range := fun p hp => by
            obtain ⟨h1, h2, sfRaw, hsfRaw, hckRaw, hMemSc⟩ := hHoistRange p hp
            obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hsfRaw
            have hjS : j < sanFuncs.length := by omega
            obtain ⟨hOrigEq, _, hScEq, _⟩ := hHoistGet j sanFuncs[j] sfRaw
              (List.getElem?_eq_getElem hjS) (by rw [List.getElem?_eq_getElem hj, hgj])
            exact ⟨h1, Nat.lt_of_lt_of_le h2 hNext2Le,
              (hSanFuncsAllProps sanFuncs[j] (List.getElem_mem hjS)).2.2.2.1 p.2 (hScEq ▸ hMemSc),
              sanFuncs[j], List.getElem_mem hjS, hOrigEq ▸ hckRaw, hScEq ▸ hMemSc⟩
          nodes_map := hNodesMap
          nodes_nodup := by rw [hNodesMap]; exact hv.buf_syms_nodup
          uncropped_ids_nodup := hUncNd
          uncropped_disjoint_hoisted := fun n hn u hu => by
            obtain ⟨h1, h2⟩ := hUncRange n hn u hu
            refine ⟨Nat.le_trans hNext1Le h1, h2, fun p hp heq => ?_⟩
            have hlt := (hHoistRange p hp).2.1
            rw [heq] at hlt; omega
          sanFuncs_nodup := hSanFuncsNodup
          sanFuncs_complete := hSanFuncsComplete
          sanFuncs_props := fun sf hsf => by
            obtain ⟨a, b, c, _, d, e⟩ := hSanFuncsAllProps sf hsf
            exact ⟨a, b, c, d, e⟩
          scopes_complete := fun r hr1 hrLt => by
            obtain ⟨sa, p, node, hFind, hSanG, hNdG, hRef, hLv, hSt, hMw, hLBS, hLBB, _, _⟩ := hScAll r hr1 hrLt
            have hNdG' : spec.loops.loops[r - 1]? = some node := by rw [loopNest_get?_eq hr1] at hNdG; exact hNdG
            obtain ⟨hStSafe, hMwSafe⟩ := hLoopsSafe (r - 1) p node hSanG hNdG'
            obtain ⟨_, _, hEvLoop⟩ := hLoopsP (r - 1) p node hSanG hNdG'
            exact ⟨sa, node, hFind, hNdG, hRef, hLv, hSt ▸ hStSafe, hMw ▸ hMwSafe, hLBS, hLBB,
              fun hS => by rw [hSt, hMw]; exact hEvLoop hExt23 hS⟩
          scopeBounds_complete := fun r hr b hb => by
            by_cases hr0 : r = 0
            · subst hr0; exact hR_complete b hb
            · have hrne : (r == 0) = false := beq_false_of_ne hr0
              obtain ⟨sa, _, _, hFind, _, _, _, _, _, _, _, _, hComp, _⟩ := hScAll r (Nat.pos_of_ne_zero hr0) hr
              obtain ⟨box, hbox, hRest⟩ := hComp b hb
              exact ⟨box, by simp [AnalyzedPipeline.scopeBoundsAt, AnalyzedPipeline.findScope?, hrne, hFind, hbox], hRest⟩
          rootBounds_extOut := fun v hvOut b hfb => by
            have hmemV : v ∈ extOutBoxes.map Prod.fst := by rw [hExtOutMap]; exact hvOut
            obtain ⟨⟨v', box⟩, hmemP, hvEq⟩ := List.mem_map.mp hmemV
            dsimp only at hvEq; rw [hvEq] at hmemP
            obtain ⟨b', hfb', _, _, _, hEvO⟩ := hExtOutP v box hmemP
            rw [hfb, Option.some.injEq] at hfb'; subst hfb'
            exact ⟨box, hR_extOut v box hmemP, fun hS hLk => hEvO hExt13 hS hLk⟩
          rootBounds_const := fun b hb cb hcb => ⟨hConstRank b hb cb hcb, hR_const b hb cb hcb⟩
          rootBounds_unconsumed := hR_uncon
          rootReqBounds_extOrConst := hR_req
          rootBounds_covers_inputs := hR_covers
          loopBounds_covers_crops := fun r hr1 hrLt sa hFind buf dim hcrop parBox piv hPar hPiv fnEnv env lbLo lbHi hEvLB => by
            obtain ⟨sa', _, _, hFind', _, _, _, _, _, _, _, _, _, hLBCov, _⟩ := hScAll r hr1 hrLt
            unfold AnalyzedPipeline.findScope? at hFind
            rw [hFind, Option.some.injEq] at hFind'; subst hFind'
            have hParEq : getBoxAssoc (if spec.loops.parentOf r == 0 then rootBounds
                else ((scopes.find? (fun s => s.ref == spec.loops.parentOf r)).map (·.bounds)).getD []) buf = some parBox := by
              unfold AnalyzedPipeline.scopeBoundsAt AnalyzedPipeline.findScope? at hPar
              by_cases hp0 : spec.loops.parentOf r = 0
              · simpa [hp0] using hPar
              · have hpne : (spec.loops.parentOf r == 0) = false := beq_false_of_ne hp0
                simp only [hpne, Bool.false_eq_true, ↓reduceIte] at hPar ⊢
                cases hFP : scopes.find? (fun s => s.ref == spec.loops.parentOf r) with
                | none => simp [hFP] at hPar
                | some saP => simpa [hFP] using hPar
            exact hLBCov buf dim hcrop parBox piv hParEq hPiv fnEnv env lbLo lbHi hEvLB
          scopeBounds_rel_parent := fun r hr1 hrLt sa hFind b hb parBox curBox hPar hCur => by
            obtain ⟨sa', _, _, hFind', _, _, _, _, _, _, _, _, _, _, hRel⟩ := hScAll r hr1 hrLt
            unfold AnalyzedPipeline.findScope? at hFind
            rw [hFind, Option.some.injEq] at hFind'; subst hFind'
            have hrne : (r == 0) = false := beq_false_of_ne (Nat.ne_of_gt hr1)
            have hCurEq : getBoxAssoc sa.bounds b.sym = some curBox := by
              simpa [AnalyzedPipeline.scopeBoundsAt, AnalyzedPipeline.findScope?, hrne, hFind] using hCur
            have hParEq : getBoxAssoc (if spec.loops.parentOf r == 0 then rootBounds
                else ((scopes.find? (fun s => s.ref == spec.loops.parentOf r)).map (·.bounds)).getD []) b.sym = some parBox := by
              unfold AnalyzedPipeline.scopeBoundsAt AnalyzedPipeline.findScope? at hPar
              by_cases hp0 : spec.loops.parentOf r = 0
              · simpa [hp0] using hPar
              · have hpne : (spec.loops.parentOf r == 0) = false := beq_false_of_ne hp0
                simp only [hpne, Bool.false_eq_true, ↓reduceIte] at hPar ⊢
                cases hFP : scopes.find? (fun s => s.ref == spec.loops.parentOf r) with
                | none => simp [hFP] at hPar
                | some saP => simpa [hFP] using hPar
            obtain ⟨r1, r2, r3, r4, r5⟩ := hRel b hb parBox curBox hParEq hCurEq
            refine ⟨r1, r2, r3, fun hni hno hnc hnt f hProd hFAnc sg hsg hsgLF outBoxes hOB => ?_, r5⟩
            have hOB' : sg.orig.outputs.mapM (fun o => getBoxAssoc sa.bounds o.buffer) = some outBoxes := by
              simpa [AnalyzedPipeline.scopeBoundsAt, AnalyzedPipeline.findScope?, hrne, hFind] using hOB
            exact r4 hni hno hnc hnt f hProd hFAnc sg hsg hsgLF outBoxes hOB'
          nodes_complete := hNodesComp
          constants_eq := rfl }

/-- **Top-Level Stage 2 Monotonicity**: given a concrete `ReqBoxValid` witness and runtime
    environment matching `ap.sanitizer`, every analyzed bound at root and inside every loop
    (under any runtime environment agreeing on root variables and binding ancestor loop vars)
    evaluates cleanly and is contained in `reqBox`, and every loop's `loopBounds` evaluates cleanly! -/
theorem analyze_mono_reqBox {spec : PipelineSpec} {sched : ResolvedSchedule} {ap : AnalyzedPipeline}
    {fnEnv : PureExprEnv} {rootEnv sanEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched)
    (hRun : analyzePipeline spec sched = .ok ap)
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hExtOutBufs : ∀ v ∈ spec.outputs, ∃ ob, rootEnv.lookupBuf v = some ob)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox) :
    (∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, ap.scopeBoundsAt 0 b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym)) ∧
    (∀ b ∈ spec.buffers, (b.sym ∈ spec.inputs ∨ b.constant.isSome = true) →
      ∀ rqBox, getBoxAssoc ap.rootReqBounds b.sym = some rqBox → BoxDimSub fnEnv sanEnv rqBox (reqBox b.sym)) ∧
    (∀ sf ∈ ap.sanFuncs,
      ∀ outBoxes, sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
        ∀ sinp ∈ sf.inputs,
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
          ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
            rawIn[d]? = some siv → (reqBox sinp.orig.buffer)[d]? = some civ →
            ∃ oi, evalPureInterval fnEnv sanEnv siv = .ok oi ∧
              OptIntervalSubset oi (some civ.min, some civ.max)) ∧
    ((∀ r, 1 ≤ r → r < spec.loops.size → ∀ node, spec.loops.get? r = some node →
        ∃ s : Int, evalPureInt fnEnv rootEnv node.step = .ok s) →
      (∀ r < spec.loops.size, ∀ curEnv : Env,
        (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v) →
        (∀ a, 1 ≤ a → spec.loops.Ancestor a r → ∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) →
        ∀ b ∈ spec.buffers, b.constant.isNone = true →
          ∀ box, ap.scopeBoundsAt r b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym)) ∧
      (∀ r, 1 ≤ r → r < spec.loops.size → ∀ sa, ap.findScope? r = some sa →
        ∀ parEnv : Env,
        (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → parEnv v = sanEnv v) →
        (∀ a, 1 ≤ a → spec.loops.Ancestor a (spec.loops.parentOf r) → ∃ v : Int, parEnv (ap.resolved.loopVar a) = some (.int v)) →
        ∃ lo hi, evalPureInterval fnEnv parEnv sa.loopBounds = .ok (some lo, some hi))) := by
  have hVal := analyzePipeline_valid hv hRun
  have hOutsNodup : spec.outputs.Nodup := (List.nodup_append.mp hv.ext_nodup).2.1
  unfold analyzePipeline at hRun
  simp only [bind, Except.bind] at hRun
  set extSyms := spec.inputs ++ spec.outputs
  set bufSyms := spec.buffers.map (·.sym)
  set san0 := Sanitizer.init extSyms sched.nextVarId
  have hwf0 : san0.WellFormed := Sanitizer.init_wellFormed fun v hvExt => by
    rw [hv.nextVarId_eq]; unfold LoopNest.size
    rcases List.mem_append.mp hvExt with hIn | hOut
    · have := mem_inputs_le_specMaxVarId hIn; omega
    · have := mem_outputs_le_specMaxVarId hOut; omega
  cases hExtOut : sanitizeExtOutputBoxes spec san0 spec.outputs with | error _ => simp [hExtOut] at hRun | ok p1 =>
  rcases p1 with ⟨extOutBoxes, san1⟩; simp only [hExtOut] at hRun
  cases hSanFs : sanitizeFuncs spec san1 spec.funcs with | error _ => simp [hSanFs] at hRun | ok p2 =>
  rcases p2 with ⟨rawSanFuncs, sanCur⟩; simp only [hSanFs] at hRun
  cases hSanLoops : sanitizeLoopNodes sanCur spec.loops.loops with | error _ => simp [hSanLoops] at hRun | ok p3 =>
  rcases p3 with ⟨sanLoops, san2⟩; simp only [hSanLoops] at hRun
  cases hIntSz : sanitizeInternalElemSizes spec san2 spec.buffers with | error _ => simp [hIntSz] at hRun | ok p4 =>
  rcases p4 with ⟨intElemSizes, san3⟩; simp only [hIntSz] at hRun
  split at hRun; · simp at hRun
  · split at hRun; · simp at hRun
    · rcases hHoist : allocateHoistedScalars san3.nextVarId rawSanFuncs with ⟨sanFuncs, hoistedScalars, nextId1⟩
      simp only [hHoist] at hRun
      cases hRoot : computeRootBounds spec sched sanFuncs extOutBoxes with | error _ => simp [hRoot] at hRun | ok pR =>
      rcases pR with ⟨rootBounds, rootReqBounds⟩; simp only [hRoot] at hRun
      cases hLoops : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops with | error _ => simp [hLoops] at hRun | ok scopes =>
      simp only [hLoops] at hRun
      cases hNodes : buildBufferNodes spec sched rootBounds scopes intElemSizes nextId1 with | error _ => simp [hNodes] at hRun | ok pN =>
      rcases pN with ⟨nodes, nextId2⟩
      simp only [hNodes, Except.ok.injEq] at hRun; subst hRun
      -- Reuse `hVal` to build `SanFuncsReady`, `SanFuncsEvalEq`, and `extOutBoxes` properties!
      have hsfr : SanFuncsReady spec sched san3 sanFuncs :=
        { nodup := hVal.sanFuncs_nodup
          complete := hVal.sanFuncs_complete
          mem_spec := fun sf hsf => (hVal.sanFuncs_props sf hsf).1
          inputs_len := fun sf hsf => (hVal.sanFuncs_props sf hsf).2.1
          inputs_safe := fun sf hsf i sinp inp hgi hgo => by
            obtain ⟨p1, p2, p3, _, p5, p6, p7, _, _, p10, _⟩ := (hVal.sanFuncs_props sf hsf).2.2.1 i sinp inp hgi hgo
            exact ⟨p1, p2, p3, p5, p6, p7, p10⟩ }
      have hEv : SanFuncsEvalEq fnEnv san3 rootEnv sanEnv sanFuncs :=
        { inputCrop_eq := fun sf hsf i sinp inp hgi hgo d icS icO h1 h2 =>
            ((hVal.sanFuncs_props sf hsf).2.2.1 i sinp inp hgi hgo).2.2.2.2.2.2.2.2.2.2.2.1 hSound |>.2.2.2.1 d icS icO h1 h2
          bounds_eq := by
            intro sf hsf i sinp inp hgi hgo dimBounds hSOut hDL d ivS ivO h1 h2
            exact ((hVal.sanFuncs_props sf hsf).2.2.1 i sinp inp hgi hgo).2.2.2.2.2.2.2.2.2.2.2.2 hSOut hDL d ivS ivO h1 h2 }
      obtain ⟨hwf1, hExt01, hExtOutMap, hExtOutP⟩ :=
        sanitizeExtOutputBoxes_props hv hwf0 rfl rfl (fun _ h => h) hOutsNodup hExtOut
      have hInit1 : san1.initVarId = sched.nextVarId := hExt01.init_eq
      obtain ⟨hwfCur, hExt1C, _, _, _⟩ := sanitizeFuncs_props hv hwf1 hInit1 (fun _ h => h) hSanFs
      obtain ⟨hwf2, hExtC2, hLenLoops, hLoopsP⟩ := sanitizeLoopNodes_props hv hwfCur (hExt1C.init_eq.trans hInit1) (fun _ h => h) hSanLoops
      obtain ⟨_, hExt23, _, _, _⟩ := sanitizeInternalElemSizes_props hv hwf2 (hExtC2.init_eq.trans (hExt1C.init_eq.trans hInit1)) (fun _ h => h) hv.buf_syms_nodup hIntSz
      have hExt13 : san1.Extends san3 := hExt1C.trans (hExtC2.trans hExt23)
      have hConstRank : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → b.dims.length = cb.dims.length :=
        fun b hb cb hcb => (hVal.rootBounds_const b hb cb hcb).1
      obtain ⟨hRSub, hRqSub, hRawSub⟩ :=
        computeRootBounds_mono hv hsfr hEv hVal.san_ext hVal.san_init hSound hReq hExtOutMap
          (fun v box hmem => by
            obtain ⟨b, hfb, hlen, hbnd, hsf, _⟩ := hExtOutP v box hmem
            exact ⟨b, hfb, hlen, hbnd, hsf san3 hExt13 hVal.san_wf⟩)
          (fun v box hmem b hfb => by
            have hvOut : v ∈ spec.outputs := by rw [← hExtOutMap]; exact List.mem_map.mpr ⟨(v, box), hmem, rfl⟩
            obtain ⟨ob, hob⟩ := hExtOutBufs v hvOut
            obtain ⟨b', hfb', _, _, _, hEvO⟩ := hExtOutP v box hmem
            rw [hfb, Option.some.injEq] at hfb'; subst hfb'
            exact ⟨ob, hob, hEvO hExt13 hSound hob⟩)
          hConstRank hRoot
      have hRootComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc rootBounds b.sym = some box ∧
          box.length = b.dims.length ∧
          BoxSafe (OkVarAtScope spec sched san3 0) box ∧
          (b.sym ∉ spec.inputs → isBoundedBox box = true) :=
        fun b hb => hVal.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hb
      refine ⟨hRSub, hRqSub, hRawSub, fun hStepsRoot => ?_⟩
      -- Extract `hLoopsSafe` and `hStepsEval` directly from `hVal.scopes_complete` + `hLoopsP`!
      have hLoopsSafe : ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode),
          sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
          ExprSafe (OkVarAtScope spec sched san3 0) p.1 ∧
          ExprSafe (OkVarAtScope spec sched san3 0) p.2 := by
        intro i p node hgp hgn
        have hiLt : i < spec.loops.loops.length := (List.getElem?_eq_some_iff.mp hgn).1
        have hr1 : 1 ≤ i + 1 := Nat.succ_pos i
        have hrLt : i + 1 < spec.loops.size := by unfold LoopNest.size; omega
        obtain ⟨sa, nd, hFind, hNdG, _, _, hStSafe, hMwSafe, _, _, _⟩ := hVal.scopes_complete (i + 1) hr1 hrLt
        rw [loopNest_get?_eq hr1] at hNdG
        have hSub : i + 1 - 1 = i := by omega
        rw [hSub, hgn, Option.some.injEq] at hNdG; subst hNdG
        have hSaEq : sa.step = p.1 ∧ sa.maxWorkers = p.2 := by
          have hP : ∀ (xs : List ((Expr × Expr) × Nat)) (init sc : List ScopeAnalysis),
              (∀ sa' ∈ init, ∀ k p', sa'.ref = k + 1 → sanLoops[k]? = some p' → sa'.step = p'.1 ∧ sa'.maxWorkers = p'.2) →
              xs.foldlM (fun sc' ((st, mw), k) => do
                let r' : LoopRef := k + 1
                let par := spec.loops.parentOf r'
                let parB ← if par == 0 then Except.ok rootBounds else match sc'.find? (fun s => s.ref == par) with
                  | some s => Except.ok s.bounds | none => Except.error (BuildError.invalidSchedule s!"parent loop {par} not analyzed before child {r'}")
                let saN ← analyzeOneLoop spec sched sanFuncs r' st mw parB
                Except.ok (sc' ++ [saN])) init = Except.ok sc →
              (∀ (idx : Nat) (item : (Expr × Expr) × Nat), xs[idx]? = some item → sanLoops[item.2]? = some item.1) →
              ∀ sa' ∈ sc, ∀ k p', sa'.ref = k + 1 → sanLoops[k]? = some p' → sa'.step = p'.1 ∧ sa'.maxWorkers = p'.2 := by
            intro xs
            induction xs with
            | nil => intro init sc hInit hF _ sa' hsa'; simp [pure, Except.pure] at hF; subst hF; exact hInit sa' hsa'
            | cons hd tl ih =>
              intro init sc hInit hF hMatch
              rcases hd with ⟨⟨st0, mw0⟩, k0⟩
              simp only [List.foldlM_cons, bind, Except.bind] at hF
              have hOneStep : ∃ saN,
                  saN.ref = k0 + 1 ∧ saN.step = st0 ∧ saN.maxWorkers = mw0 ∧
                  tl.foldlM (fun sc' ((st, mw), k) => do
                    let r' : LoopRef := k + 1
                    let par := spec.loops.parentOf r'
                    let parB ← if par == 0 then Except.ok rootBounds else match sc'.find? (fun s => s.ref == par) with
                      | some s => Except.ok s.bounds | none => Except.error (BuildError.invalidSchedule s!"parent loop {par} not analyzed before child {r'}")
                    let saN ← analyzeOneLoop spec sched sanFuncs r' st mw parB
                    Except.ok (sc' ++ [saN])) (init ++ [saN]) = Except.ok sc := by
                have hFieldsOf : ∀ parB saN,
                    analyzeOneLoop spec sched sanFuncs (k0 + 1) st0 mw0 parB = .ok saN →
                    saN.ref = k0 + 1 ∧ saN.step = st0 ∧ saN.maxWorkers = mw0 := by
                  intro parB saN hOne
                  unfold analyzeOneLoop at hOne; simp only [bind, Except.bind] at hOne
                  split at hOne; · simp at hOne
                  · split at hOne
                    · split at hOne; · simp at hOne
                      · split at hOne; · simp at hOne
                        · simp only [Except.ok.injEq] at hOne; subst hOne; exact ⟨rfl, rfl, rfl⟩
                    · simp at hOne
                by_cases hp0 : spec.loops.parentOf (k0 + 1) = 0
                · simp only [hp0, beq_self_eq_true, ↓reduceIte] at hF
                  cases hOne : analyzeOneLoop spec sched sanFuncs (k0 + 1) st0 mw0 rootBounds with
                  | error _ => simp [hOne] at hF
                  | ok saN =>
                    simp only [hOne] at hF
                    obtain ⟨h1, h2, h3⟩ := hFieldsOf _ _ hOne
                    exact ⟨saN, h1, h2, h3, hF⟩
                · have hpne : (spec.loops.parentOf (k0 + 1) == 0) = false := beq_false_of_ne hp0
                  simp only [hpne, Bool.false_eq_true, ↓reduceIte] at hF
                  cases hFP : init.find? (fun s => s.ref == spec.loops.parentOf (k0 + 1)) with
                  | none => simp [hFP] at hF
                  | some sP =>
                    simp only [hFP] at hF
                    cases hOne : analyzeOneLoop spec sched sanFuncs (k0 + 1) st0 mw0 sP.bounds with
                    | error _ => simp [hOne] at hF
                    | ok saN =>
                      simp only [hOne] at hF
                      obtain ⟨h1, h2, h3⟩ := hFieldsOf _ _ hOne
                      exact ⟨saN, h1, h2, h3, hF⟩
              obtain ⟨saN, hRefN, hStN, hMwN, hNext⟩ := hOneStep
              apply ih (init ++ [saN]) sc _ hNext (fun idx it hit => hMatch (idx + 1) it (by simpa using hit))
              intro sa' hsa' k p' hRef' hGet'
              rcases List.mem_append.mp hsa' with hOld | hNew
              · exact hInit sa' hOld k p' hRef' hGet'
              · simp only [List.mem_singleton] at hNew; subst hNew
                have hkEq : k = k0 := Nat.succ.inj (hRef'.symm.trans hRefN)
                subst hkEq
                have hm0 := hMatch 0 ((st0, mw0), k) rfl
                rw [hGet', Option.some.injEq] at hm0
                exact ⟨hStN.trans (congrArg Prod.fst hm0).symm, hMwN.trans (congrArg Prod.snd hm0).symm⟩
          have hSaRef : sa.ref = i + 1 := by have hp := List.find?_some hFind; exact beq_iff_eq.mp hp
          exact hP sanLoops.zipIdx [] scopes (by simp) hLoops
            (fun idx it hit => by
              have hlt : idx < sanLoops.length := by have := (List.getElem?_eq_some_iff.mp hit).1; simpa using this
              simp only [List.getElem?_zipIdx, List.getElem?_eq_getElem hlt, Nat.zero_add,
                Option.map_some, Option.some.injEq] at hit
              rw [← hit]; exact List.getElem?_eq_getElem hlt)
            sa (List.mem_of_find?_eq_some hFind) i p hSaRef hgp
        exact ⟨hSaEq.1 ▸ hStSafe, hSaEq.2 ▸ hMwSafe⟩
      have hStepsEval : ∀ (i : Nat) (p : Expr × Expr), sanLoops[i]? = some p → ∃ sVal : Int, evalPureInt fnEnv sanEnv p.1 = .ok sVal := by
        intro i p hgp
        have hiLt : i < spec.loops.loops.length := by have := (List.getElem?_eq_some_iff.mp hgp).1; omega
        have hr1 : 1 ≤ i + 1 := Nat.succ_pos i
        have hrLt : i + 1 < spec.loops.size := by unfold LoopNest.size; omega
        have hgn : spec.loops.loops[i]? = some spec.loops.loops[i] := List.getElem?_eq_getElem hiLt
        have hNdG : spec.loops.get? (i + 1) = some spec.loops.loops[i] := by
          rw [loopNest_get?_eq hr1]; simp
        obtain ⟨s, hs⟩ := hStepsRoot (i + 1) hr1 hrLt _ hNdG
        obtain ⟨_, _, hEvL⟩ := hLoopsP i p _ hgp hgn
        exact ⟨s, by rw [(hEvL hExt23 hSound).1]; exact hs⟩
      constructor
      · intro r hr curEnv hAgree0 hAncBound b hb hnc box hBox
        by_cases hr0 : r = 0
        · subst hr0
          obtain ⟨bx, hbx, _, hSf, _⟩ := hRootComplete b hb
          have hget : getBoxAssoc rootBounds b.sym = some box := by simpa [AnalyzedPipeline.scopeBoundsAt] using hBox
          rw [hget, Option.some.injEq] at hbx; subst hbx
          exact boxDimSub_agreeOn hSf (fun v hv0 => (hAgree0 v hv0).symm) (hRSub b hb hnc box hget)
        · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
          have hrne : (r == 0) = false := beq_false_of_ne hr0
          obtain ⟨hMonoSc, _⟩ := analyzeAllLoops_mono hv hVal.san_wf hVal.san_ext hVal.san_init
            hsfr hEv hSound hAgree0 hReq hLenLoops hLoopsSafe hStepsEval hRootComplete hRSub hr hAncBound hLoops
          obtain ⟨sa, _, hFind, _, hRef, _⟩ := hVal.scopes_complete r hr1 hr
          unfold AnalyzedPipeline.findScope? at hFind
          have hget : getBoxAssoc sa.bounds b.sym = some box := by
            simpa [AnalyzedPipeline.scopeBoundsAt, AnalyzedPipeline.findScope?, hrne, hFind] using hBox
          exact hMonoSc sa (List.mem_of_find?_eq_some hFind) (by rw [hRef]; exact LoopNest.Ancestor.refl r) b hb hnc box hget
      · intro r hr1 hrLt sa hFind parEnv hAgree0 hParAncBound
        have hParLt : spec.loops.parentOf r < spec.loops.size :=
          Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
        obtain ⟨_, hLBMono⟩ := analyzeAllLoops_mono hv hVal.san_wf hVal.san_ext hVal.san_init
          hsfr hEv hSound hAgree0 hReq hLenLoops hLoopsSafe hStepsEval hRootComplete hRSub hParLt hParAncBound hLoops
        have hRef : sa.ref = r := by have := List.find?_some hFind; exact beq_iff_eq.mp this
        exact hLBMono sa (List.mem_of_find?_eq_some hFind) (hRef ▸ LoopNest.Ancestor.refl _)

end Slinky.Builder
