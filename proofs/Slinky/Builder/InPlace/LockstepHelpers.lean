/-
HeapDimsPreserved, PhiExt, BufMaskOk, and unified callback transport lemmas.
-/

module

public import Slinky.Builder.InPlace.Refines

@[expose] public section

namespace Slinky.Builder

/-! #### Internal Combinators -/

local macro "peel_eval " h:term " => " v:ident : tactic =>
  `(tactic| (
    have hRel__ := $h
    split at hRel__
    case h_2 => rename_i hL__ hR__; simp only [hL__, hR__, bind, Except.bind]; exact hRel__
    case h_3 => cases hRel__
    rename_i hL__ hR__; simp only [hL__, hR__, bind, Except.bind]; clear hL__ hR__
    rcases hRel__ with ⟨$v:ident, hS1__, hS2__⟩; simp only [hS1__, hS2__]; clear hS1__ hS2__))

local macro "bridge_rel " h:term : tactic =>
  `(tactic| (
    have hBr__ := $h
    split at hBr__
    · rename_i hL__ hR__; simp only [hL__, hR__]; exact hBr__
    · rename_i hL__ hR__; simp only [hL__, hR__]; exact hBr__
    · cases hBr__))

local macro "close_int " h:ident : tactic =>
  `(tactic| (peel_monad at $h:ident; rcases $h:ident with ⟨hEq__, _⟩; cases hEq__; exact False.elim))

private theorem list_foldlM_eval_rel {α β : Type} {P : α → Prop}
    {f₁ f₂ : RuntimeState → α → Except EvalError (β × RuntimeState)} {st₁ st₂ : RuntimeState} :
    ∀ (xs : List α) (acc : List β), (∀ x ∈ xs, P x) →
      (∀ x, P x → match f₁ st₁ x, f₂ st₂ x with
        | .ok (v₁, s₁), .ok (v₂, s₂) => v₁ = v₂ ∧ s₁ = st₁ ∧ s₂ = st₂
        | .error e₁, .error e₂ => e₁ = e₂ | _, _ => False) →
      match xs.foldlM (fun (a, s) x => do let (v, s') ← f₁ s x; .ok (a ++ [v], s')) (acc, st₁),
            xs.foldlM (fun (a, s) x => do let (v, s') ← f₂ s x; .ok (a ++ [v], s')) (acc, st₂) with
      | .ok (bs₁, s₁), .ok (bs₂, s₂) => bs₁ = bs₂ ∧ s₁ = st₁ ∧ s₂ = st₂
      | .error e₁, .error e₂ => e₁ = e₂ | _, _ => False
  | [], _, _, _ => ⟨rfl, rfl, rfl⟩
  | x :: xs, acc, hP, hstep => by
    simp only [List.foldlM_cons]
    peel_eval hstep x (hP x List.mem_cons_self) => hEq
    rw [hEq]
    exact list_foldlM_eval_rel xs (acc ++ [_]) (fun y hy => hP y (List.mem_cons_of_mem _ hy)) hstep

private theorem list_foldl_inv {α β : Type} (P : β → Prop) (f : β → α → β)
    (hf : ∀ b a, P b → P (f b a)) : ∀ (xs : List α) (b : β), P b → P (xs.foldl f b)
  | [], _, h => h
  | x :: xs, b, h => list_foldl_inv P f hf xs (f b x) (hf b x h)

private theorem list_foldl_rel {α β : Type} (R : β → β → Prop) (f : β → α → β)
    (hf : ∀ b₁ b₂ a, R b₁ b₂ → R (f b₁ a) (f b₂ a)) :
    ∀ (xs : List α) (b₁ b₂ : β), R b₁ b₂ → R (xs.foldl f b₁) (xs.foldl f b₂)
  | [], _, _, h => h
  | x :: xs, b₁, b₂, h => list_foldl_rel R f hf xs (f b₁ x) (f b₂ x) (hf b₁ b₂ x h)

/-! #### Pure Expression Wrappers, `HeapDimsPreserved`, `PhiExt` & `BufMaskOk` Lemmas -/

section PureExprWrappers
variable {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)

theorem evalIntExpr_rel {e : Expr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    (hP : isPureExpr e = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalIntExpr fnEnv taskDone envOpt stOpt e, evalIntExpr fnEnv taskDone envOrig stOrig e with
    | .ok (n1, s1), .ok (n2, s2) => n1 = n2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold evalIntExpr
  have hE := evalExpr_rel fnEnv taskDone e envOpt envOrig stOpt stOrig hP hV
  split at hE
  · rename_i v1 _ v2 _ h1 h2; simp only [h1, h2, bind, Except.bind]
    rcases hE with ⟨hVE, hS1, hS2⟩
    cases v1 <;> cases v2 <;> simp [ValRel] at hVE ⊢; exact ⟨hVE, hS1, hS2⟩
  · rename_i h1 h2; simp only [h1, h2, bind, Except.bind]; exact hE
  · cases hE

theorem evalOptIntExpr_rel {oe : Option Expr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    (defVal : Int) (hP : isPureOptExpr oe = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalOptIntExpr fnEnv taskDone envOpt stOpt oe defVal,
          evalOptIntExpr fnEnv taskDone envOrig stOrig oe defVal with
    | .ok (n1, s1), .ok (n2, s2) => n1 = n2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  cases oe with | none => simp [evalOptIntExpr] | some _ => exact evalIntExpr_rel fnEnv taskDone hP hV

theorem evalIntervalExpr_rel {iv : IntervalExpr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    (hP : isPureIntervalExpr iv = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalIntervalExpr fnEnv taskDone envOpt stOpt iv,
          evalIntervalExpr fnEnv taskDone envOrig stOrig iv with
    | .ok (i1, s1), .ok (i2, s2) => i1 = i2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold isPureIntervalExpr at hP; simp_bool at hP; unfold evalIntervalExpr
  cases hMin : iv.min with | none => rfl | some loE =>
  cases hMax : iv.max with | none => rfl | some hiE =>
  simp only [hMin, hMax, isPureOptExpr] at hP
  peel_eval evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1 hV => hLo
  peel_eval evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.2 hV => hHi
  simp [hLo, hHi]

theorem evalIntervalExprWithDefault_rel {iv : IntervalExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState} (defIv : Interval) (hP : isPureIntervalExpr iv = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalIntervalExprWithDefault fnEnv taskDone envOpt stOpt iv defIv,
          evalIntervalExprWithDefault fnEnv taskDone envOrig stOrig iv defIv with
    | .ok (i1, s1), .ok (i2, s2) => i1 = i2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold isPureIntervalExpr at hP; simp_bool at hP; unfold evalIntervalExprWithDefault
  peel_eval evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) defIv.min hP.1 hV => hLo
  peel_eval evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) defIv.max hP.2 hV => hHi
  simp [hLo, hHi]

theorem evalOptIntervalExpr_rel {iv : IntervalExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState} (hP : isPureIntervalExpr iv = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalOptIntervalExpr fnEnv taskDone envOpt stOpt iv,
          evalOptIntervalExpr fnEnv taskDone envOrig stOrig iv with
    | .ok (p1, s1), .ok (p2, s2) => p1 = p2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  rcases iv with ⟨min?, max?⟩; unfold isPureIntervalExpr at hP; simp_bool at hP; unfold evalOptIntervalExpr
  cases min? <;> cases max?
  · exact ⟨rfl, rfl, rfl⟩
  · peel_eval evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.2 hV => hHi; simp [hHi]
  · peel_eval evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1 hV => hLo; simp [hLo]
  · peel_eval evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1 hV => hLo
    peel_eval evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.2 hV => hHi; simp [hLo, hHi]

theorem evalOptIntervalList_rel {bounds : List IntervalExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState} (hP : bounds.all isPureIntervalExpr = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalOptIntervalList fnEnv taskDone envOpt stOpt bounds,
          evalOptIntervalList fnEnv taskDone envOrig stOrig bounds with
    | .ok (bs1, s1), .ok (bs2, s2) => bs1 = bs2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold evalOptIntervalList
  bridge_rel list_foldlM_eval_rel (f₁ := evalOptIntervalExpr fnEnv taskDone envOpt)
    (f₂ := evalOptIntervalExpr fnEnv taskDone envOrig) (st₁ := stOpt) (st₂ := stOrig) bounds [] (List.all_eq_true.mp hP)
    fun _ hiv => by bridge_rel evalOptIntervalExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hiv hV

theorem evalDimExpr_rel {d : DimExpr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    (defS defF : Int) (hP : isPureDimExpr d = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalDimExpr fnEnv taskDone envOpt stOpt d defS defF,
          evalDimExpr fnEnv taskDone envOrig stOrig d defS defF with
    | .ok (d1, s1), .ok (d2, s2) => d1 = d2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold isPureDimExpr at hP; simp_bool at hP; unfold evalDimExpr
  peel_eval evalIntervalExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hV => hIv
  peel_eval evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) defS hP.1.2 hV => hSt
  peel_eval evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) defF hP.2 hV => hFo
  simp [hIv, hSt, hFo]

theorem evalDimExprs_rel {dims : List DimExpr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    (defS defF : Int) (hP : dims.all isPureDimExpr = true)
    (hV : ∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) :
    match evalDimExprs fnEnv taskDone envOpt stOpt dims defS defF,
          evalDimExprs fnEnv taskDone envOrig stOrig dims defS defF with
    | .ok (ds1, s1), .ok (ds2, s2) => ds1 = ds2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold evalDimExprs
  bridge_rel list_foldlM_eval_rel (f₁ := fun s d => evalDimExpr fnEnv taskDone envOpt s d defS defF)
    (f₂ := fun s d => evalDimExpr fnEnv taskDone envOrig s d defS defF) (st₁ := stOpt) (st₂ := stOrig) dims [] (List.all_eq_true.mp hP)
    fun _ hd => by bridge_rel evalDimExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) defS defF hd hV

end PureExprWrappers

theorem buildMakeBufferVal_rel {φ : AllocId → Option AllocId}
    {baseOpt? baseOrig? : Option RuntimeVal} (es : Int) (dims : List DimVal)
    (hBase : match baseOpt?, baseOrig? with | none, none => True | some v1, some v2 => ValRel φ v1 v2 | _, _ => False) :
    match buildMakeBufferVal baseOpt? es dims, buildMakeBufferVal baseOrig? es dims with
    | .ok b1, .ok b2 => BufRel φ b1 b2 | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold buildMakeBufferVal
  cases baseOpt? <;> cases baseOrig? <;> try exact False.elim hBase
  · exact ⟨rfl, rfl, rfl, trivial⟩
  · rename_i v1 v2; cases v1 <;> cases v2 <;> try exact False.elim hBase
    · rename_i n1 n2; simp only [ValRel] at hBase; subst hBase
      by_cases hn : n1 = 0 <;> simp [hn, BufRel, BackingRel]
    · rfl
    · rename_i p1 p2; cases p1 <;> cases p2 <;> try exact False.elim hBase
      · exact ⟨rfl, rfl, rfl, trivial⟩
      · exact ⟨rfl, rfl, by rw [hBase.1], hBase.2⟩
    · rfl

/-- Heap metadata preservation across a pure-sequential execution step: every allocation
    that already existed in `h` retains its dimensions, element size, storage type, and
    liveness in `h'`. (Allocations created and freed *within* the step did not exist in `h`.) -/
def HeapMetaPreserved (h h' : Heap) : Prop :=
  ∀ id a, h.get? id = some a →
    ∃ a', h'.get? id = some a' ∧
      a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧ a'.storage = a.storage ∧ a'.alive = a.alive

theorem heapMetaPreserved_refl (h : Heap) : HeapMetaPreserved h h :=
  fun _ a ha => ⟨a, ha, rfl, rfl, rfl, rfl⟩

theorem heapMetaPreserved_trans {h₁ h₂ h₃ : Heap}
    (h12 : HeapMetaPreserved h₁ h₂) (h23 : HeapMetaPreserved h₂ h₃) :
    HeapMetaPreserved h₁ h₃ := fun id a ha => by
  obtain ⟨a₂, ha₂, hd₂, he₂, hs₂, hal₂⟩ := h12 id a ha
  obtain ⟨a₃, ha₃, hd₃, he₃, hs₃, hal₃⟩ := h23 id a₂ ha₂
  exact ⟨a₃, ha₃, hd₃.trans hd₂, he₃.trans he₂, hs₃.trans hs₂, hal₃.trans hal₂⟩

private theorem heapMetaPreserved_append (h : Heap) (aNew : Alloc) :
    HeapMetaPreserved h ⟨h.allocs ++ [aNew]⟩ := fun id a ha =>
  ⟨a, by unfold Heap.get?; rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp ha).1]; exact ha,
    rfl, rfl, rfl, rfl⟩

private theorem freeIfAlive_length (h : Heap) (id : AllocId) :
    (h.freeIfAlive id).allocs.length = h.allocs.length := by
  unfold Heap.freeIfAlive
  cases h.allocs[id.id]? with | none => rfl | some a => cases hAl : a.alive <;> simp [hAl]

private theorem freeIfAlive_get? (h : Heap) (id j : AllocId) :
    (h.freeIfAlive id).get? j =
      if j = id then (h.get? j).map fun a => if a.alive then { a with alive := false } else a
      else h.get? j := by
  unfold Heap.freeIfAlive Heap.get?
  by_cases hEq : j = id
  · subst hEq; cases hG : h.allocs[j.id]? with
    | none => simp [hG]
    | some a => cases hAl : a.alive <;> simp [hAl, List.getElem?_set_self (List.getElem?_eq_some_iff.mp hG).1, hG]
  · have hNeId : id.id ≠ j.id := fun h' => hEq ((allocId_eq_iff j id).mpr h'.symm)
    simp only [hEq, ↓reduceIte]
    cases h.allocs[id.id]? with | none => rfl | some a => cases hAl : a.alive <;> simp [hAl, List.getElem?_set_ne hNeId]

theorem heapMetaPreserved_length_le {h h' : Heap} (hM : HeapMetaPreserved h h') :
    h.allocs.length ≤ h'.allocs.length := by
  cases hLen : h.allocs.length with
  | zero => exact Nat.zero_le _
  | succ n =>
    have hLt : n < h.allocs.length := by omega
    obtain ⟨_, ha', _, _, _, _⟩ := hM ⟨n⟩ h.allocs[n] (List.getElem?_eq_getElem hLt)
    have hLt' : n < h'.allocs.length := (List.getElem?_eq_some_iff.mp ha').1; omega

theorem heapMetaPreserved_writeBuf {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hw : h.writeBuf b c v = some h') : HeapMetaPreserved h h' := by
  intro id a ha; unfold Heap.writeBuf at hw; split at hw
  · cases hw
  · cases hb : b.backing <;> simp [hb] at hw; rename_i idW
    cases hgW : h.get? idW with | none => simp [hgW] at hw | some aW =>
    simp only [hgW] at hw; split at hw <;> [simp only [Option.some.injEq] at hw; cases hw]
    subst h'; unfold Heap.get? at ha ⊢
    by_cases hEqId : idW.id = id.id
    · have hLtW := (List.getElem?_eq_some_iff.mp hgW).1
      have hEqA : a = aW := Option.some.inj (by rw [← ha, ← hEqId]; exact hgW)
      subst hEqA; rw [← hEqId, List.getElem?_set_self hLtW]; exact ⟨_, rfl, rfl, rfl, rfl, rfl⟩
    · rw [List.getElem?_set_ne hEqId]; exact ⟨a, ha, rfl, rfl, rfl, rfl⟩

theorem heapMetaPreserved_freeIfAlive_of_ge {h h' : Heap} {id : AllocId}
    (hM : HeapMetaPreserved h h') (hGe : h.allocs.length ≤ id.id) :
    HeapMetaPreserved h (h'.freeIfAlive id) := fun j a hj => by
  have hLt := (List.getElem?_eq_some_iff.mp hj).1
  have hNe : j ≠ id := fun hEq => by rw [hEq] at hLt; omega
  obtain ⟨a', ha', hD, hE, hS, hA⟩ := hM j a hj
  exact ⟨a', by rw [freeIfAlive_get?]; simp [hNe, ha'], hD, hE, hS, hA⟩

theorem bufMaskOk_of_heapMetaPreserved {mask : AllocId → Coord → Prop} {h h' : Heap}
    (hFresh : ∀ id : AllocId, h.allocs.length ≤ id.id → ∀ k, mask id k)
    (hM : HeapMetaPreserved h h') {b : BufferVal} (hB : BufMaskOk mask h b) :
    BufMaskOk mask h' b := fun id a' hBk hG' c hC => by
  by_cases hLt : id.id < h.allocs.length
  · have hG : h.get? id = some h.allocs[id.id] := List.getElem?_eq_getElem hLt
    obtain ⟨a'', ha'', hDims, _, _, _⟩ := hM id _ hG
    rw [Option.some.inj (hG'.symm.trans ha''), hDims]; exact hB id _ hBk hG c hC
  · exact hFresh id (Nat.le_of_not_lt hLt) _

theorem bufMaskOk_of_unmasked {mask : AllocId → Coord → Prop} {h : Heap} {b : BufferVal}
    (hU : ∀ id, b.backing = .alloc id → ∀ k, mask id k) :
    BufMaskOk mask h b := fun id _ hBk _ _ _ => hU id hBk _

/-- Monotone extension of `φ`: preserves all existing mappings, and any newly mapped pair lies
    strictly beyond the old heap lengths. -/
def PhiExt (hOpt hOrig : Heap) (φ φ' : AllocId → Option AllocId) : Prop :=
  (∀ id1 id2, φ id1 = some id2 → φ' id1 = some id2) ∧
  (∀ id1 id2, φ' id1 = some id2 → φ id1 = some id2 ∨
    (hOpt.allocs.length ≤ id1.id ∧ hOrig.allocs.length ≤ id2.id))

theorem phiExt_refl (hOpt hOrig : Heap) (φ : AllocId → Option AllocId) :
    PhiExt hOpt hOrig φ φ := ⟨fun _ _ h => h, fun _ _ h => Or.inl h⟩

theorem phiExt_trans {hOpt₁ hOrig₁ hOpt₂ hOrig₂ : Heap} {φ₁ φ₂ φ₃ : AllocId → Option AllocId}
    (hLenOpt : hOpt₁.allocs.length ≤ hOpt₂.allocs.length)
    (hLenOrig : hOrig₁.allocs.length ≤ hOrig₂.allocs.length)
    (h12 : PhiExt hOpt₁ hOrig₁ φ₁ φ₂) (h23 : PhiExt hOpt₂ hOrig₂ φ₂ φ₃) :
    PhiExt hOpt₁ hOrig₁ φ₁ φ₃ :=
  ⟨fun i1 i2 h => h23.1 i1 i2 (h12.1 i1 i2 h), fun i1 i2 h =>
    match h23.2 i1 i2 h with
    | .inl h2 => h12.2 i1 i2 h2
    | .inr ⟨hL1, hL2⟩ => .inr ⟨Nat.le_trans hLenOpt hL1, Nat.le_trans hLenOrig hL2⟩⟩

section PhiExtMono
variable {hOpt hOrig : Heap} {φ φ' : AllocId → Option AllocId} (hExt : PhiExt hOpt hOrig φ φ')
include hExt

theorem backingRel_of_phiExt {bk1 bk2 : BufBacking} (h : BackingRel φ bk1 bk2) :
    BackingRel φ' bk1 bk2 := by
  cases bk1 <;> cases bk2 <;> simp only [BackingRel] at h ⊢ <;> [exact hExt.1 _ _ h; exact h]

theorem bufRel_of_phiExt {b1 b2 : BufferVal} (h : BufRel φ b1 b2) :
    BufRel φ' b1 b2 := ⟨h.1, h.2.1, h.2.2.1, backingRel_of_phiExt hExt h.2.2.2⟩

theorem valRel_of_phiExt {r1 r2 : RuntimeVal} (h : ValRel φ r1 r2) :
    ValRel φ' r1 r2 := by
  cases r1 <;> cases r2 <;> try exact False.elim h
  · exact h
  · exact bufRel_of_phiExt hExt h
  · rename_i p1 p2; cases p1 <;> cases p2 <;> simp only [ValRel] at h ⊢
    exact ⟨h.1, backingRel_of_phiExt hExt h.2⟩
  · exact h

end PhiExtMono

theorem envRel_of_step {n₀ : Nat} {φ φ' : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt hOpt' hOrig : Heap} {envOpt envOrig : Env}
    (hn0 : n₀ ≤ hOpt.allocs.length)
    (hFresh : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, mask id k)
    (hExt : PhiExt hOpt hOrig φ φ') (hM : HeapMetaPreserved hOpt hOpt')
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    EnvRel n₀ φ' mask tracked hOpt' envOpt envOrig where
  val_rel := fun v => by
    have hv := hE.val_rel v
    cases h1 : envOpt v <;> cases h2 : envOrig v <;> simp only [h1, h2] at hv ⊢
    exact valRel_of_phiExt hExt hv
  mask_ok := fun v b hv => bufMaskOk_of_heapMetaPreserved hFresh hM (hE.mask_ok v b hv)
  tracked_ok := hE.tracked_ok
  range_ok := hE.range_ok
  init_live := fun v rv id a' hv hHas hLt hG' => by
    have hG : hOpt.get? id = some hOpt.allocs[id.id] := List.getElem?_eq_getElem (Nat.lt_of_lt_of_le hLt hn0)
    obtain ⟨a'', ha'', _, _, _, hAl⟩ := hM id _ hG
    rw [Option.some.inj (hG'.symm.trans ha''), hAl]; exact hE.init_live v rv id _ hv hHas hLt hG

section BufRelOps
variable {φ : AllocId → Option AllocId} {b1 b2 : BufferVal} (h : BufRel φ b1 b2)
include h

theorem bufRel_clone : BufRel φ b1.clone b2.clone := h

theorem bufRel_cropDim (d : Nat) (lo hi : Int) : BufRel φ (b1.cropDim d lo hi) (b2.cropDim d lo hi) := by
  rcases b1 with ⟨_, _, _, _⟩; rcases b2 with ⟨_, _, _, _⟩; rcases h with ⟨rfl, rfl, rfl, hBk⟩
  unfold BufferVal.cropDim; split
  · refine ⟨rfl, rfl, rfl, ?_⟩; dsimp only; split <;> [trivial; exact hBk]
  · exact ⟨rfl, rfl, rfl, hBk⟩

theorem bufRel_cropBuffer (bounds : List (Option Int × Option Int)) :
    BufRel φ (b1.cropBuffer bounds) (b2.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  refine list_foldl_rel (BufRel φ) _ (fun c1 c2 ⟨⟨_, _⟩, d⟩ hc => ?_) bounds.zipIdx b1 b2 h
  dsimp only; split
  · rw [show c1.dim d = c2.dim d by simp [BufferVal.dim, hc.2.1]]; exact bufRel_cropDim hc d _ _
  · exact hc

theorem bufRel_sliceDim (d : Nat) (atVal : Int) : BufRel φ (b1.sliceDim d atVal) (b2.sliceDim d atVal) := by
  rcases b1 with ⟨_, _, _, _⟩; rcases b2 with ⟨_, _, _, _⟩; rcases h with ⟨rfl, rfl, rfl, hBk⟩
  unfold BufferVal.sliceDim; split
  · refine ⟨rfl, rfl, rfl, ?_⟩; dsimp only; split <;> [exact hBk; trivial]
  · exact ⟨rfl, rfl, rfl, hBk⟩

theorem bufRel_sliceBuffer (atCoords : List (Option Int)) :
    BufRel φ (b1.sliceBuffer atCoords) (b2.sliceBuffer atCoords) := by
  unfold BufferVal.sliceBuffer
  refine list_foldl_rel (BufRel φ) _ (fun c1 c2 ⟨at?, d⟩ hc => ?_) atCoords.zipIdx.reverse b1 b2 h
  cases at? with | none => exact hc | some v => exact bufRel_sliceDim hc d v

theorem bufRel_transpose (perm : List (Option Nat)) : BufRel φ (b1.transpose perm) (b2.transpose perm) := by
  rcases b1 with ⟨_, _, _, _⟩; rcases b2 with ⟨_, _, _, _⟩; rcases h with ⟨rfl, rfl, rfl, hBk⟩
  exact ⟨rfl, rfl, rfl, hBk⟩

end BufRelOps

theorem axisExpr_sliceDim_eval_of_inRange (ae : AxisExpr) (n d : Nat) (atVal : Int) (c : Coord)
    (hRange : ∀ p ∈ ae.terms, p.1 < n) :
    (ae.sliceDim d atVal).eval c =
      ae.eval ((List.range n).map fun k =>
        if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0) := by
  set cFull : Coord := (List.range n).map fun k =>
    if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0
  have hShift : ∀ (xs : List (Nat × Int)) (init : Int),
      xs.foldl (fun s0 (j, w) => s0 + w * cFull.getD j 0) init =
      init + xs.foldl (fun s0 (j, w) => s0 + w * cFull.getD j 0) 0 := by
    intro xs; induction xs with
    | nil => simp
    | cons _ _ ih => intro init; simp only [List.foldl_cons]; rw [ih (init + _), ih (0 + _)]; omega
  have hApp (a : AxisExpr) (p : Nat × Int) :
      ({ a with terms := a.terms ++ [p] } : AxisExpr).eval c = a.eval c + p.2 * c.getD p.1 0 := by
    simp [AxisExpr.eval, List.foldl_append]; omega
  have hFold : ∀ (ts : List (Nat × Int)) (acc : AxisExpr), (∀ p ∈ ts, p.1 < n) →
      (ts.foldl (fun acc (k, s) =>
        if k == d then { acc with offset := acc.offset + s * atVal }
        else if k > d then { acc with terms := acc.terms ++ [(k - 1, s)] }
        else { acc with terms := acc.terms ++ [(k, s)] }) acc).eval c =
      acc.eval c + ts.foldl (fun s0 (k, s) => s0 + s * cFull.getD k 0) 0 := by
    intro ts; induction ts with
    | nil => intro _ _; simp
    | cons t tr ih =>
      intro acc hts; rcases t with ⟨k, s⟩; simp only [List.foldl_cons]
      rw [ih _ (fun p hp => hts p (List.mem_cons_of_mem _ hp)), hShift tr (0 + s * cFull.getD k 0),
        show cFull.getD k 0 = if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0 by
          simp [List.getD, cFull, hts (k, s) List.mem_cons_self]]
      by_cases hkd : k = d
      · subst hkd; simp only [beq_self_eq_true, ↓reduceIte, Nat.lt_irrefl, AxisExpr.eval]; omega
      · by_cases hlt : k < d
        · have : ¬ k > d := by omega
          simp only [beq_false_of_ne hkd, Bool.false_eq_true, ↓reduceIte, this, hlt]; rw [hApp]; dsimp only; omega
        · have : k > d := by omega
          simp only [beq_false_of_ne hkd, Bool.false_eq_true, ↓reduceIte, this, hlt, hkd]; rw [hApp]; dsimp only; omega
  unfold AxisExpr.sliceDim; rw [hFold ae.terms ⟨ae.offset, []⟩ hRange]; simp [AxisExpr.eval]

section BufMaskOkOps
variable {mask : AllocId → Coord → Prop} {h : Heap} {b : BufferVal} (hM : BufMaskOk mask h b)
include hM

theorem bufMaskOk_cropDim (d : Nat) (lo hi : Int) : BufMaskOk mask h (b.cropDim d lo hi) := by
  unfold BufferVal.cropDim; split
  · rename_i hd; intro id a hBk hG c hC
    dsimp only at hBk; split at hBk
    · cases hBk
    · refine hM id a hBk hG c fun i di hdi => ?_
      by_cases hid : i = d
      · subst hid; rw [← Option.some.inj ((List.getElem?_eq_getElem hd).symm.trans hdi)]
        rcases hC i _ (by rw [List.getElem?_set_self hd]) with hBr | ⟨hLo, hHi⟩
        · exact Or.inl hBr
        · exact Or.inr ⟨by dsimp only at hLo; omega, by dsimp only at hHi; omega⟩
      · exact hC i di (by rw [List.getElem?_set_ne (Ne.symm hid)]; exact hdi)
  · exact hM

theorem bufMaskOk_cropBuffer (bounds : List (Option Int × Option Int)) :
    BufMaskOk mask h (b.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  refine list_foldl_inv (BufMaskOk mask h) _ (fun cur ⟨⟨_, _⟩, d⟩ hm => ?_) bounds.zipIdx b hM
  dsimp only; split <;> [exact bufMaskOk_cropDim hm d _ _; exact hm]

theorem bufMaskOk_sliceDim (hR : BufCoordMapInRange b) (d : Nat) (atVal : Int) :
    BufMaskOk mask h (b.sliceDim d atVal) := by
  unfold BufferVal.sliceDim; split
  · rename_i hd; intro id a hBk hG c hC
    dsimp only at hBk; split at hBk
    · rename_i hContAt
      set cFull : Coord := (List.range b.dims.length).map fun k =>
        if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0
      have hCb : b.ContainsCoord cFull := fun i di hdi => by
        have hi := (List.getElem?_eq_some_iff.mp hdi).1
        rw [show cFull.getD i 0 = if i < d then c.getD i 0 else if i = d then atVal else c.getD (i - 1) 0 by
          simp [List.getD, cFull, hi]]
        by_cases hlt : i < d
        · simp only [hlt, ↓reduceIte]; exact hC i di (by rw [List.getElem?_eraseIdx_of_lt hlt]; exact hdi)
        · by_cases heq : i = d
          · subst heq; simp only [hlt, ↓reduceIte]
            rw [← Option.some.inj ((List.getElem?_eq_getElem hi).symm.trans hdi)]
            exact (DimVal.contains_iff _ _).mp hContAt
          · simp only [hlt, heq, ↓reduceIte]
            exact hC (i - 1) di (by rw [List.getElem?_eraseIdx_of_ge (by omega), show i - 1 + 1 = i by omega]; exact hdi)
      have hToAlloc : (CoordMap.sliceDim b.coordMap d atVal).eval c = b.toAllocCoord cFull := by
        unfold CoordMap.sliceDim CoordMap.eval BufferVal.toAllocCoord; rw [List.map_map]
        exact List.map_congr_left fun ae hae =>
          axisExpr_sliceDim_eval_of_inRange ae b.dims.length d atVal c (hR ae hae)
      show mask id (foldCoord a.dims ((CoordMap.sliceDim b.coordMap d atVal).eval c))
      rw [hToAlloc]; exact hM id a hBk hG cFull hCb
    · cases hBk
  · exact hM

theorem bufMaskOk_sliceBuffer (hR : BufCoordMapInRange b) (atCoords : List (Option Int)) :
    BufMaskOk mask h (b.sliceBuffer atCoords) := by
  unfold BufferVal.sliceBuffer
  refine (list_foldl_inv (fun cur => BufMaskOk mask h cur ∧ BufCoordMapInRange cur) _
    (fun cur ⟨at?, d⟩ ⟨hm, hr⟩ => ?_) atCoords.zipIdx.reverse b ⟨hM, hR⟩).1
  cases at? with | none => exact ⟨hm, hr⟩ | some v => exact ⟨bufMaskOk_sliceDim hm hr d v, bufCoordMapInRange_sliceDim hr d v⟩

end BufMaskOkOps

theorem backing_of_cropDim (b : BufferVal) (d : Nat) (lo hi : Int) :
    (b.cropDim d lo hi).backing = b.backing ∨ (b.cropDim d lo hi).backing = .none := by
  unfold BufferVal.cropDim; split
  · dsimp only; split <;> [exact Or.inr rfl; exact Or.inl rfl]
  · exact Or.inl rfl

theorem backing_of_cropBuffer (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).backing = b.backing ∨ (b.cropBuffer bounds).backing = .none := by
  unfold BufferVal.cropBuffer
  refine list_foldl_inv (fun cur => cur.backing = b.backing ∨ cur.backing = .none) _
    (fun cur ⟨⟨_, _⟩, d⟩ hc => ?_) bounds.zipIdx b (Or.inl rfl)
  dsimp only; split
  · rcases backing_of_cropDim cur d _ _ with h1 | h2 <;> [rw [h1]; exact Or.inr h2]; exact hc
  · exact hc

theorem backing_of_sliceDim (b : BufferVal) (d : Nat) (atVal : Int) :
    (b.sliceDim d atVal).backing = b.backing ∨ (b.sliceDim d atVal).backing = .none := by
  unfold BufferVal.sliceDim; split
  · dsimp only; split <;> [exact Or.inl rfl; exact Or.inr rfl]
  · exact Or.inl rfl

theorem backing_of_sliceBuffer (b : BufferVal) (atCoords : List (Option Int)) :
    (b.sliceBuffer atCoords).backing = b.backing ∨ (b.sliceBuffer atCoords).backing = .none := by
  unfold BufferVal.sliceBuffer
  refine list_foldl_inv (fun cur => cur.backing = b.backing ∨ cur.backing = .none) _
    (fun cur ⟨at?, d⟩ hc => ?_) atCoords.zipIdx.reverse b (Or.inl rfl)
  cases at? with
  | none => exact hc
  | some v => rcases backing_of_sliceDim cur d v with h1 | h2 <;> [rw [h1]; exact Or.inr h2]; exact hc

theorem backing_of_transpose (b : BufferVal) (perm : List (Option Nat)) :
    (b.transpose perm).backing = b.backing := rfl

theorem backing_of_makeBuffer {baseVal? : Option RuntimeVal} {es : Int} {dims : List DimVal}
    {buf : BufferVal} (h : buildMakeBufferVal baseVal? es dims = .ok buf) :
    buf.backing = .none ∨ ∃ p, baseVal? = some (.ptr (some p)) ∧ buf.backing = p.backing := by
  unfold buildMakeBufferVal at h
  cases baseVal? with
  | none => peel_monad at h; subst buf; exact Or.inl rfl
  | some bv =>
    cases bv with
    | int n => by_cases hn : n = 0 <;> simp [hn] at h; subst buf; exact Or.inl rfl
    | ptr p? => cases p? with
      | none => peel_monad at h; subst buf; exact Or.inl rfl
      | some p => peel_monad at h; subst buf; exact Or.inr ⟨p, rfl, rfl⟩
    | _ => simp at h

/- Pure expression evaluation cannot fabricate an `AllocId` not reachable through mentioned variables. -/
mutual

theorem evalExpr_noAllocId (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) (targetId : AllocId) :
    ∀ (e : Expr) (env : Env) (st st' : RuntimeState) (rv : RuntimeVal),
      isPureExpr e = true →
      (∀ v rv0, env v = some rv0 → exprMentionsVar v e = true → ¬ ValHasAllocId targetId rv0) →
      evalExpr fnEnv taskDone env st e = .ok (rv, st') →
      ¬ ValHasAllocId targetId rv
  | .var sym, env, _, _, rv, _, hNo, hEv => by
    simp only [evalExpr] at hEv; cases hv : env sym with | none => simp [hv] at hEv | some v0 =>
    simp only [hv] at hEv; peel_monad at hEv; rcases hEv with ⟨rfl, _⟩
    exact hNo sym v0 hv (by simp [exprMentionsVar])
  | .bufField _ _, _, _, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv; split at hEv <;> [close_int hEv; cases hEv]
  | .const _, _, _, _, _, _, _, hEv => by simp only [evalExpr] at hEv; close_int hEv
  | .constBuf _, _, _, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨rfl, _⟩; simp [ValHasAllocId, BufferVal.ofConst]
  | .letE lets body, env, st, st', rv, hP, hNo, hEv => by
    simp only [isPureExpr, Bool.and_eq_true] at hP; simp only [evalExpr] at hEv
    split_ok hEv : evalLetExprBindings fnEnv taskDone env st lets => ⟨env₁, st₁⟩, hL
    have hNoEnv' := evalLetExprBindings_noAllocId fnEnv taskDone targetId lets env st env₁ st₁ hP.1
      (fun v rv0 hv hm => hNo v rv0 hv (by simp [exprMentionsVar, hm])) hL
    refine evalExpr_noAllocId fnEnv taskDone targetId body env₁ st₁ st' rv hP.2 (fun v rv0 hv0 hmB => ?_) hEv
    rcases hNoEnv' v rv0 hv0 with hNew | ⟨_, hOld⟩ <;> [exact hNew; exact hNo v rv0 hOld (by simp [exprMentionsVar, hmB])]
  | .binOp op a b, env, st, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv
    split_ok hEv : evalExpr fnEnv taskDone env st a => ⟨v1, s1⟩, h1
    split_ok hEv : evalExpr fnEnv taskDone env s1 b => ⟨v2, s2⟩, h2
    split_ok hEv : evalBinOp op v1 v2 => r, h3
    peel_monad at hEv; rcases hEv with ⟨rfl, _⟩
    unfold evalBinOp at h3; split at h3 <;> cases h3 <;> exact False.elim
  | .not a, env, st, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv; split_ok hEv : evalExpr fnEnv taskDone env st a => ⟨_, _⟩, h1; close_int hEv
  | .select c t f, env, st, st', rv, hP, hNo, hEv => by
    simp only [isPureExpr, Bool.and_eq_true] at hP; simp only [evalExpr] at hEv
    split_ok hEv : evalExpr fnEnv taskDone env st c => ⟨_, s1⟩, h1
    split at hEv
    · exact evalExpr_noAllocId fnEnv taskDone targetId t env s1 st' rv hP.1.2 (fun v rv0 hv hm => hNo v rv0 hv (by simp [exprMentionsVar, hm])) hEv
    · exact evalExpr_noAllocId fnEnv taskDone targetId f env s1 st' rv hP.2 (fun v rv0 hv hm => hNo v rv0 hv (by simp [exprMentionsVar, hm])) hEv
  | .call fnId args, env, st, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv
    split_ok hEv : evalIntExprList fnEnv taskDone env st args => ⟨vs, _⟩, h1
    split_some hEv : fnEnv fnId vs => _, h2; close_int hEv
  | .intrinsic fn args, env, st, _, rv, hP, hNo, hEv => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    cases fn with
    | abs =>
      rcases args with _ | ⟨_ | e, _ | _⟩ <;> simp only [evalExpr] at hEv; any_goals cases hEv
      split_ok hEv : evalExpr fnEnv taskDone env st e => ⟨v1, _⟩, h1
      cases v1 <;> simp at hEv; rcases hEv with ⟨rfl, _⟩; exact False.elim
    | andThen | orElse =>
      simp only [evalExpr] at hEv
      obtain ⟨_, hn⟩ := evalShortCircuit_returns_int fnEnv taskDone args _ env st rv _ hEv
      subst hn; exact False.elim
    | bufferAt =>
      rcases args with _ | ⟨_ | e0, r⟩ <;> try simp [evalExpr] at hEv
      cases e0 <;> simp only [evalExpr] at hEv; any_goals cases hEv
      rename_i sym
      cases hL : env.lookupBuf sym with | none => simp [hL] at hEv | some b0 =>
      simp only [hL] at hEv; split_ok hEv : evalOptIntExprList fnEnv taskDone env st r => ⟨_, _⟩, hO
      peel_monad at hEv; rcases hEv with ⟨rfl, _⟩
      have hNoB := hNo sym (.buf b0) (env_eq_some_buf_of_lookupBuf hL) (by simp [exprMentionsVar, exprMentionsVarOptList])
      unfold BufferVal.bufferAt; split <;> [exact False.elim; (dsimp only; split <;> [exact False.elim; exact hNoB])]
    | bufferSizeBytes | validateBuffer =>
      rcases args with _ | ⟨_ | e0, _ | _⟩ <;> try simp [evalExpr] at hEv
      cases e0 <;> simp only [evalExpr] at hEv; any_goals cases hEv
      split at hEv <;> close_int hEv
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [isPureIntrinsic] at hP

theorem evalLetExprBindings_noAllocId (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) (targetId : AllocId) :
    ∀ (lets : List (Var × Expr)) (env : Env) (st : RuntimeState) (env' : Env) (st' : RuntimeState),
      isPureExprLets lets = true →
      (∀ v rv0, env v = some rv0 → exprMentionsVarLets v lets = true → ¬ ValHasAllocId targetId rv0) →
      evalLetExprBindings fnEnv taskDone env st lets = .ok (env', st') →
      ∀ v rv, env' v = some rv →
        (¬ ValHasAllocId targetId rv) ∨ (lets.any (fun p => p.1 == v) = false ∧ env v = some rv)
  | [], _, _, _, _, _, _, hEv, _, _, hv => by
    simp only [evalLetExprBindings] at hEv; peel_monad at hEv; rcases hEv with ⟨rfl, _⟩; exact Or.inr ⟨rfl, hv⟩
  | (w, e) :: rest, env, st, env', st', hP, hNo, hEv, v, rv, hv => by
    simp only [isPureExprLets, Bool.and_eq_true] at hP; simp only [evalLetExprBindings] at hEv
    split_ok hEv : evalExpr fnEnv taskDone env st e => ⟨v1, s1⟩, h1
    have hNoE := evalExpr_noAllocId fnEnv taskDone targetId e env st s1 v1 hP.1
      (fun u rvu hu hm => hNo u rvu hu (by simp [exprMentionsVarLets, hm])) h1
    have hNoRest : ∀ u rvu, (env.set w v1) u = some rvu → exprMentionsVarLets u rest = true →
        ¬ ValHasAllocId targetId rvu := fun u rvu hu hm => by
      by_cases huw : u = w
      · subst huw; rw [Env.set_same, Option.some.injEq] at hu; subst rvu; exact hNoE
      · rw [Env.set_ne _ _ huw] at hu; exact hNo u rvu hu (by simp [exprMentionsVarLets, hm])
    rcases evalLetExprBindings_noAllocId fnEnv taskDone targetId rest (env.set w v1) s1 env' st' hP.2 hNoRest hEv v rv hv with hN | ⟨hNotR, hOld⟩
    · exact Or.inl hN
    · by_cases hvw : v = w
      · subst hvw; rw [Env.set_same, Option.some.injEq] at hOld; subst rv; exact Or.inl hNoE
      · rw [Env.set_ne _ _ hvw] at hOld; exact Or.inr ⟨by simp [beq_false_of_ne (Ne.symm hvw), hNotR], hOld⟩

end

theorem evalExpr_unmasked_of_not_mentions {mask : AllocId → Coord → Prop} {tracked : List Var}
    (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) {e : Expr} {env : Env} {st st' : RuntimeState}
    {rv : RuntimeVal} (hP : isPureExpr e = true)
    (hTr : ∀ v rv0, env v = some rv0 → v ∉ tracked → ∀ id, ValHasAllocId id rv0 → ∀ k, mask id k)
    (hNot : exprMentionsAnyVar tracked e = false)
    (hEv : evalExpr fnEnv taskDone env st e = .ok (rv, st')) :
    ∀ id, ValHasAllocId id rv → ∀ k, mask id k := fun id hHas k => by
  by_contra hNotM
  refine evalExpr_noAllocId fnEnv taskDone id e env st st' rv hP (fun v rv0 hv hm hId => ?_) hEv hHas
  exact hNotM (hTr v rv0 hv (fun hmem => absurd hm (by simp [List.any_eq_false.mp hNot v hmem])) id hId k)

theorem evalLetExprBindings_unmasked_of_not_mentions {mask : AllocId → Coord → Prop}
    {tracked : List Var} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {lets : List (Var × Expr)} {env env' : Env} {st st' : RuntimeState}
    (hP : isPureExprLets lets = true)
    (hTr : ∀ v rv0, env v = some rv0 → v ∉ tracked → ∀ id, ValHasAllocId id rv0 → ∀ k, mask id k)
    (hNot : exprLetsMentionsAny tracked lets = false)
    (hEv : evalLetExprBindings fnEnv taskDone env st lets = .ok (env', st')) :
    ∀ v rv, env' v = some rv →
      (v ∉ tracked ∨ lets.any (fun p => p.1 == v) = true) →
      ∀ id, ValHasAllocId id rv → ∀ k, mask id k := fun v rv hv hCond id hHas k => by
  by_contra hNotM
  have hNo : ∀ u rvu, env u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId id rvu :=
    fun u rvu hu hm hId => hNotM (hTr u rvu hu (fun hmem => absurd hm (by simp [List.any_eq_false.mp hNot u hmem])) id hId k)
  rcases evalLetExprBindings_noAllocId fnEnv taskDone id lets env st env' st' hP hNo hEv v rv hv with hN | ⟨hNotB, hOld⟩
  · exact hN hHas
  · rcases hCond with hvNotTr | hBound
    · exact hNotM (hTr v rv hOld hvNotTr id hHas k)
    · rw [hNotB] at hBound; cases hBound

section EnvRelSet
variable {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
  {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
  (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) (sym : Var)
include hE

private theorem envRel_set_aux {tracked' : List Var} {rvOpt rvOrig : RuntimeVal} (hVal : ValRel φ rvOpt rvOrig)
    (hMask : ∀ b, rvOpt = .buf b → BufMaskOk mask hOpt b)
    (hTrSym : sym ∉ tracked' → ∀ id, ValHasAllocId id rvOpt → ∀ k, mask id k)
    (hTrKeep : ∀ v, v ≠ sym → v ∉ tracked' → v ∉ tracked)
    (hRange : EnvCoordMapInRange (envOpt.set sym rvOpt))
    (hLive : ∀ id a, ValHasAllocId id rvOpt → id.id < n₀ → hOpt.get? id = some a → a.alive = true) :
    EnvRel n₀ φ mask tracked' hOpt (envOpt.set sym rvOpt) (envOrig.set sym rvOrig) where
  val_rel := fun v => by
    by_cases hv : v = sym
    · subst hv; simp [Env.set_same, hVal]
    · rw [Env.set_ne _ _ hv, Env.set_ne _ _ hv]; exact hE.val_rel v
  mask_ok := fun v b hEq => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; exact hMask b hEq
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.mask_ok v b hEq
  tracked_ok := fun v rv hEq hNot => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; subst rv; exact hTrSym hNot
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.tracked_ok v rv hEq (hTrKeep v hv hNot)
  range_ok := hRange
  init_live := fun v rv id a hEq hHas hLt hG => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; subst rv; exact hLive id a hHas hLt hG
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.init_live v rv id a hEq hHas hLt hG

theorem envRel_set_buf_tracked {bOpt bOrig : BufferVal}
    (hB : BufRel φ bOpt bOrig) (hM : BufMaskOk mask hOpt bOpt) (hR : BufCoordMapInRange bOpt)
    (hL : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true) :
    EnvRel n₀ φ mask (sym :: tracked.filter (· != sym)) hOpt
      (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) :=
  envRel_set_aux hE sym hB (fun _ h => by cases h; exact hM)
    (fun hNot => absurd List.mem_cons_self hNot)
    (fun v hv hNot hm => hNot (List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hm, by simp [hv]⟩)))
    (envCoordMapInRange_set_buf hE.range_ok sym hR) hL

theorem envRel_set_buf_unmasked {bOpt bOrig : BufferVal}
    (hB : BufRel φ bOpt bOrig) (hU : ∀ id, bOpt.backing = .alloc id → ∀ k, mask id k)
    (hR : BufCoordMapInRange bOpt)
    (hL : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true) :
    EnvRel n₀ φ mask (tracked.filter (· != sym)) hOpt
      (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) :=
  envRel_set_aux hE sym hB (fun _ h => by cases h; exact bufMaskOk_of_unmasked hU)
    (fun _ => hU) (fun v hv hNot hm => hNot (List.mem_filter.mpr ⟨hm, by simp [hv]⟩))
    (envCoordMapInRange_set_buf hE.range_ok sym hR) hL

theorem envRel_set_int (n : Int) :
    EnvRel n₀ φ mask (tracked.filter (· != sym)) hOpt
      (envOpt.set sym (.int n)) (envOrig.set sym (.int n)) :=
  envRel_set_aux hE sym (show ValRel φ (.int n) (.int n) from rfl)
    (fun _ h => by cases h) (fun _ _ h => by cases h)
    (fun v hv hNot hm => hNot (List.mem_filter.mpr ⟨hm, by simp [hv]⟩))
    (envCoordMapInRange_set_nonBuf hE.range_ok sym fun _ h => by cases h)
    (fun _ _ h => by cases h)

end EnvRelSet

theorem execCopyStmt_rel {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    {srcOpt srcOrig dstOpt dstOrig : BufferVal} {srcX : List Expr} {dstX : List Var}
    {padOpt? padOrig? : Option BufferVal}
    (hP : isPureExprList srcX = true) (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hSrc : BufRel φ srcOpt srcOrig) (hSrcM : BufMaskOk mask stOpt.heap srcOpt)
    (hDst : BufRel φ dstOpt dstOrig)
    (hPad : match padOpt?, padOrig? with
      | none, none => True | some p1, some p2 => BufRel φ p1 p2 ∧ BufMaskOk mask stOpt.heap p1 | _, _ => False) :
    match execCopyStmt fnEnv taskDone envOpt stOpt srcOpt srcX dstOpt dstX padOpt?,
          execCopyStmt fnEnv taskDone envOrig stOrig srcOrig srcX dstOrig dstX padOrig? with
    | .ok s1, .ok s2 =>
      StateRel n₀ φ mask s1 s2 ∧ HeapMetaPreserved stOpt.heap s1.heap ∧ HeapMetaPreserved stOrig.heap s2.heap
    | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  unfold execCopyStmt; rw [bufRel_isEmpty hDst, bufRel_isNull hDst]
  by_cases hSkip : (dstOrig.isEmpty || dstOrig.isNull) = true
  · simp only [hSkip, ↓reduceIte, pure, Except.pure]; exact ⟨hSt, heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  · simp only [hSkip, Bool.false_eq_true, ↓reduceIte, show dstOpt.domain = dstOrig.domain by simp [BufferVal.domain, hDst.2.1]]
    have hVRel := hE.val_rel; have hFresh0 := hSt.1.mask_fresh
    generalize hh1 : stOpt.heap = hOpt0 at hSrcM hPad hFresh0 ⊢; generalize hh2 : stOrig.heap = hOrig0
    have hM1 : HeapMetaPreserved hOpt0 stOpt.heap := hh1 ▸ heapMetaPreserved_refl _
    have hM2 : HeapMetaPreserved hOrig0 stOrig.heap := hh2 ▸ heapMetaPreserved_refl _
    clear hh1 hh2 hE
    have hCopyStep : ∀ {sOpt sOrig : RuntimeState} {rOpt rOrig : BufferVal} (c cR : Coord),
        StateRel n₀ φ mask sOpt sOrig → HeapMetaPreserved hOpt0 sOpt.heap → HeapMetaPreserved hOrig0 sOrig.heap →
        BufRel φ rOpt rOrig → BufMaskOk mask hOpt0 rOpt →
        (sOpt.heap.readBuf rOpt cR = none ∧ sOrig.heap.readBuf rOrig cR = none) ∨
        ∃ v, sOpt.heap.readBuf rOpt cR = some v ∧ sOrig.heap.readBuf rOrig cR = some v ∧
          ((sOpt.heap.writeBuf dstOpt c v = none ∧ sOrig.heap.writeBuf dstOrig c v = none) ∨
           ∃ h1 h2, sOpt.heap.writeBuf dstOpt c v = some h1 ∧ sOrig.heap.writeBuf dstOrig c v = some h2 ∧
             StateRel n₀ φ mask { sOpt with heap := h1 } { sOrig with heap := h2 } ∧
             HeapMetaPreserved hOpt0 h1 ∧ HeapMetaPreserved hOrig0 h2) := fun {sOpt sOrig rOpt rOrig} c cR hS hM1 hM2 hRB hRM => by
      rw [bufRel_readBuf hS.1 hRB (bufMaskOk_of_heapMetaPreserved hFresh0 hM1 hRM) cR]
      cases hR : sOrig.heap.readBuf rOrig cR with
      | none => exact Or.inl ⟨rfl, rfl⟩
      | some v =>
        refine Or.inr ⟨v, rfl, rfl, ?_⟩
        have hW := bufRel_writeBuf hS.1 hDst c v
        cases hw1 : sOpt.heap.writeBuf dstOpt c v with
        | none => cases hw2 : sOrig.heap.writeBuf dstOrig c v <;> simp [hw1, hw2] at hW ⊢
        | some h1 =>
          cases hw2 : sOrig.heap.writeBuf dstOrig c v with
          | none => simp [hw1, hw2] at hW
          | some h2 =>
            simp only [hw1, hw2] at hW
            exact Or.inr ⟨h1, h2, rfl, rfl, ⟨hW.1, hS.2.1, hS.2.2.1, hS.2.2.2⟩,
              heapMetaPreserved_trans hM1 (heapMetaPreserved_writeBuf hw1),
              heapMetaPreserved_trans hM2 (heapMetaPreserved_writeBuf hw2)⟩
    revert stOpt stOrig hSt hM1 hM2
    induction Box.allCoords dstOrig.domain with
    | nil => intro _ _ hS h1 h2; exact ⟨hS, h1, h2⟩
    | cons c cs ih =>
      intro sOpt sOrig hS hM1 hM2; simp only [List.foldlM_cons]
      have hVBind : ∀ v, match bindOutputCoords envOpt dstX c v, bindOutputCoords envOrig dstX c v with
          | none, none => True | some r1, some r2 => ValRel φ r1 r2 | _, _ => False :=
        list_foldl_rel (fun e1 e2 => ∀ v, match e1 v, e2 v with | none, none => True | some r1, some r2 => ValRel φ r1 r2 | _, _ => False)
          _ (fun e1 e2 ⟨w, _⟩ hv v => by
            dsimp only; by_cases hvw : v = w
            · subst hvw; simp [Env.set_same, ValRel]
            · rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact hv v)
          dstX.zipIdx envOpt envOrig hVRel
      peel_eval evalIntExprList_rel fnEnv taskDone srcX _ _ sOpt sOrig hP hVBind => hEqC
      rename_i c2 _
      rw [hEqC, show (!srcOpt.isNull && srcOpt.containsCoord c2) = (!srcOrig.isNull && srcOrig.containsCoord c2) by
        rw [bufRel_isNull hSrc, bufRel_containsCoord hSrc]]
      by_cases hInSrc : (!srcOrig.isNull && srcOrig.containsCoord c2) = true
      · simp only [hInSrc, ↓reduceIte]
        rcases hCopyStep c c2 hS hM1 hM2 hSrc hSrcM with ⟨r1, r2⟩ | ⟨_, r1, r2, ⟨w1, w2⟩ | ⟨_, _, w1, w2, hS', h1', h2'⟩⟩
        · simp [r1, r2]
        · simp [r1, r2, w1, w2]
        · simp only [r1, r2, w1, w2]; exact ih hS' h1' h2'
      · simp only [hInSrc, Bool.false_eq_true, ↓reduceIte]
        cases padOpt? <;> cases padOrig? <;> try exact False.elim hPad
        · exact ih hS hM1 hM2
        · rename_i pb1 pb2; rcases hPad with ⟨hPB, hPM⟩; dsimp only
          rw [show (!pb1.isNull && pb1.containsCoord c) = (!pb2.isNull && pb2.containsCoord c) by
            rw [bufRel_isNull hPB, bufRel_containsCoord hPB]]
          by_cases hInPad : (!pb2.isNull && pb2.containsCoord c) = true
          · simp only [hInPad, ↓reduceIte]
            rcases hCopyStep c c hS hM1 hM2 hPB hPM with ⟨r1, r2⟩ | ⟨_, r1, r2, ⟨w1, w2⟩ | ⟨_, _, w1, w2, hS', h1', h2'⟩⟩
            · simp [r1, r2]
            · simp [r1, r2, w1, w2]
            · simp only [r1, r2, w1, w2]; exact ih hS' h1' h2'
          · simp only [hInPad, Bool.false_eq_true, ↓reduceIte]

theorem heapRel_alloc_sync {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {hOpt hOrig : Heap} (hH : HeapRel n₀ φ mask hOpt hOrig)
    (dims : List DimVal) (es : Int) (storage : MemoryType) :
    let rOpt := hOpt.alloc dims es storage
    let rOrig := hOrig.alloc dims es storage
    let φ' : AllocId → Option AllocId := fun id => if id == rOpt.1 then some rOrig.1 else φ id
    HeapRel n₀ φ' mask rOpt.2.2 rOrig.2.2 ∧ PhiExt hOpt hOrig φ φ' ∧
    HeapMetaPreserved hOpt rOpt.2.2 ∧ HeapMetaPreserved hOrig rOrig.2.2 ∧
    BufRel φ' rOpt.2.1 rOrig.2.1 ∧ (∀ k, mask rOpt.1 k) := by
  dsimp only
  set id1 : AllocId := ⟨hOpt.allocs.length⟩; set id2 : AllocId := ⟨hOrig.allocs.length⟩
  set h1' : Heap := ⟨hOpt.allocs ++ [Alloc.empty dims es storage]⟩
  set h2' : Heap := ⟨hOrig.allocs ++ [Alloc.empty dims es storage]⟩
  set φ' : AllocId → Option AllocId := fun id => if id == id1 then some id2 else φ id
  have hNe1 : ∀ id : AllocId, id.id < hOpt.allocs.length → id ≠ id1 := fun _ hid heq => by rw [heq] at hid; exact Nat.lt_irrefl _ hid
  have hNe2 : ∀ id : AllocId, id.id < hOrig.allocs.length → id ≠ id2 := fun _ hid heq => by rw [heq] at hid; exact Nat.lt_irrefl _ hid
  have hH' : HeapRel n₀ φ' mask h1' h2' :=
    { n0_le_opt := by simp [h1']; have := hH.n0_le_opt; omega
      n0_le_orig := by simp [h2']; have := hH.n0_le_orig; omega
      init_fixed := fun id hid => by
        obtain ⟨hφ, hM, hG⟩ := hH.init_fixed id hid
        have hLt1 := Nat.lt_of_lt_of_le hid hH.n0_le_opt; have hLt2 := Nat.lt_of_lt_of_le hid hH.n0_le_orig
        refine ⟨by simp [φ', hNe1 id hLt1, hφ], hM, ?_⟩
        unfold Heap.get? at hG ⊢; simp [h1', h2', List.getElem?_append_left hLt1, List.getElem?_append_left hLt2, hG]
      dom_lt := fun i1 i2 hφ => by
        simp only [φ'] at hφ; by_cases hEq : i1 = id1
        · subst hEq; simp at hφ; subst hφ; simp [h1', h2', id1, id2]
        · simp [hEq] at hφ; obtain ⟨h1, h2⟩ := hH.dom_lt i1 i2 hφ; simp [h1', h2']; omega
      inj := fun i1 j1 i2 h1 h2 => by
        simp only [φ'] at h1 h2; by_cases he1 : i1 = id1 <;> by_cases he2 : j1 = id1
        · rw [he1, he2]
        · simp [he1, he2] at h1 h2; exact absurd h1.symm (hNe2 i2 (hH.dom_lt j1 i2 h2).2)
        · simp [he1, he2] at h1 h2; exact absurd h2.symm (hNe2 i2 (hH.dom_lt i1 i2 h1).2)
        · simp [he1, he2] at h1 h2; exact hH.inj i1 j1 i2 h1 h2
      mask_fresh := fun id hid k => hH.mask_fresh id (by simp [h1'] at hid; omega) k
      alloc_rel := fun i1 i2 a1 a2 hφ hg1 hg2 => by
        simp only [φ'] at hφ; by_cases hEq : i1 = id1
        · subst hEq; simp at hφ; subst i2
          unfold Heap.get? at hg1 hg2; simp [h1', h2', id1, id2] at hg1 hg2
          subst hg1; subst hg2; exact ⟨allocCompat_refl _, fun _ _ _ => rfl⟩
        · simp [hEq] at hφ; obtain ⟨hLt1, hLt2⟩ := hH.dom_lt i1 i2 hφ; unfold Heap.get? at hg1 hg2
          rw [show h1'.allocs[i1.id]? = hOpt.allocs[i1.id]? from List.getElem?_append_left hLt1] at hg1
          rw [show h2'.allocs[i2.id]? = hOrig.allocs[i2.id]? from List.getElem?_append_left hLt2] at hg2
          exact hH.alloc_rel i1 i2 a1 a2 hφ hg1 hg2 }
  have hExt : PhiExt hOpt hOrig φ φ' :=
    ⟨fun i1 i2 hφ => by simp [φ', hNe1 i1 (hH.dom_lt i1 i2 hφ).1, hφ],
     fun i1 i2 hφ => by
       simp only [φ'] at hφ; by_cases hEq : i1 = id1
       · subst hEq; simp at hφ; subst hφ; exact .inr ⟨Nat.le_refl _, Nat.le_refl _⟩
       · simp [hEq] at hφ; exact .inl hφ⟩
  exact ⟨hH', hExt, heapMetaPreserved_append _ _, heapMetaPreserved_append _ _,
    ⟨rfl, rfl, rfl, by simp [Heap.alloc, BackingRel]⟩, hH.mask_fresh id1 (Nat.le_refl _)⟩

theorem heapRel_freeIfAlive_sync {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {hOpt hOrig : Heap}
    (hH : HeapRel n₀ φ mask hOpt hOrig) {idOpt idOrig : AllocId}
    (hφ : φ idOpt = some idOrig) (hGe : n₀ ≤ idOpt.id) :
    HeapRel n₀ φ mask (hOpt.freeIfAlive idOpt) (hOrig.freeIfAlive idOrig) := by
  have hGeOrig := heapRel_init_id_ge hH hφ hGe
  exact
    { n0_le_opt := by rw [freeIfAlive_length]; exact hH.n0_le_opt
      n0_le_orig := by rw [freeIfAlive_length]; exact hH.n0_le_orig
      init_fixed := fun id hid => by
        obtain ⟨h1, h2, h3⟩ := hH.init_fixed id hid
        exact ⟨h1, h2, by
          rw [freeIfAlive_get?, freeIfAlive_get?]
          simp [show id ≠ idOpt from fun h => by rw [h] at hid; omega,
                show id ≠ idOrig from fun h => by rw [h] at hid; omega, h3]⟩
      dom_lt := fun i1 i2 hi => by rw [freeIfAlive_length, freeIfAlive_length]; exact hH.dom_lt i1 i2 hi
      inj := hH.inj
      mask_fresh := fun id hid k => hH.mask_fresh id (by rw [freeIfAlive_length] at hid; exact hid) k
      alloc_rel := fun i1 i2 a1 a2 hi hg1 hg2 => by
        rw [freeIfAlive_get?] at hg1 hg2; by_cases hEq1 : i1 = idOpt
        · subst hEq1; have hEq2 := Option.some.inj (hi.symm.trans hφ); subst hEq2
          simp only [↓reduceIte] at hg1 hg2
          obtain ⟨b1, hG1, hg1⟩ := option_map_eq_some.mp hg1; obtain ⟨b2, hG2, hg2⟩ := option_map_eq_some.mp hg2
          obtain ⟨hComp, _⟩ := hH.alloc_rel i1 i2 b1 b2 hi hG1 hG2; rw [hComp.2.2.1] at hg1
          cases hAl : b2.alive <;> simp only [hAl, Bool.false_eq_true, ↓reduceIte] at hg1 hg2 <;> (subst a1; subst a2)
          · exact ⟨hComp, fun hT => by rw [hComp.2.2.1, hAl] at hT; cases hT⟩
          · exact ⟨⟨hComp.1, hComp.2.1, rfl, hComp.2.2.2⟩, fun hT => by cases hT⟩
        · have hNe2 : i2 ≠ idOrig := fun h => hEq1 (hH.inj i1 idOpt idOrig (h ▸ hi) hφ)
          simp only [hEq1, hNe2, ↓reduceIte] at hg1 hg2; exact hH.alloc_rel i1 i2 a1 a2 hi hg1 hg2 }

/-! #### Unified Callback Transport Lemmas (Normal + Target In-Place Calls) -/

private theorem mem_filterMap_allocId?_iff {bs : List BufferVal} {id : AllocId} :
    id ∈ bs.filterMap BufferVal.allocId? ↔ ∃ ob ∈ bs, ob.backing = .alloc id := by
  simp only [List.mem_filterMap, BufferVal.allocId?, BufBacking.allocId?]
  exact ⟨fun ⟨ob, hob, h⟩ => by cases hb : ob.backing <;> simp [hb] at h; subst h; exact ⟨ob, hob, hb⟩,
    fun ⟨ob, hob, h⟩ => ⟨ob, hob, by simp [h]⟩⟩

private theorem containsCoord_of_ContainsCoord {ob : BufferVal} {c : Coord}
    (hC : ob.ContainsCoord c) : ob.containsCoord c = true := by
  unfold BufferVal.containsCoord; rw [List.all_eq_true]
  rintro ⟨d, i⟩ hp; obtain ⟨idx, hidx, hgi⟩ := List.getElem_of_mem hp
  have hidx' : idx < ob.dims.length := by simpa using hidx
  rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi; obtain ⟨h1, h2⟩ := hgi
  simp only [Nat.zero_add] at h2; subst h2
  exact (DimVal.contains_iff d _).mpr (hC idx d (by rw [List.getElem?_eq_getElem hidx', h1]))

private theorem bufRel_backing_alloc_exists {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    {id1 : AllocId} (hB : BufRel φ b1 b2) (hBk1 : b1.backing = .alloc id1) :
    ∃ id2, b2.backing = .alloc id2 ∧ φ id1 = some id2 := by
  have hbr := hB.2.2.2; rw [hBk1] at hbr
  cases hb2 : b2.backing <;> simp [hb2, BackingRel] at hbr; exact ⟨_, rfl, hbr⟩

private theorem bufRel_backing_alloc_right {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    {id1 id2 : AllocId} (hB : BufRel φ b1 b2) (hBk1 : b1.backing = .alloc id1) (hφ : φ id1 = some id2) :
    b2.backing = .alloc id2 := by
  obtain ⟨_, hBk2, hφ'⟩ := bufRel_backing_alloc_exists hB hBk1
  rw [Option.some.inj (hφ'.symm.trans hφ)] at hBk2; exact hBk2

private theorem bufRel_backing_alloc_left {φ : AllocId → Option AllocId} {b1 b2 : BufferVal}
    {id1 id2 : AllocId} (hInj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1)
    (hB : BufRel φ b1 b2) (hBk2 : b2.backing = .alloc id2) (hφ : φ id1 = some id2) :
    b1.backing = .alloc id1 := by
  have hbr := hB.2.2.2; rw [hBk2] at hbr
  cases hb1 : b1.backing <;> simp [hb1, BackingRel] at hbr; rw [hInj _ _ _ hbr hφ]

private theorem inMath_eq_of_rel {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {hOpt hOrig : Heap} {inBufsOpt inBufsOrig : List BufferVal}
    (hH : HeapRel n₀ φ mask hOpt hOrig) (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 →
      BufRel φ b1 b2 ∧ BufMaskOk mask hOpt b1) :
    inBufsOpt.map (readMathBuf hOpt) = inBufsOrig.map (readMathBuf hOrig) := by
  apply List.ext_getElem?; intro i; simp only [List.getElem?_map]
  by_cases hi : i < inBufsOpt.length
  · have hi' : i < inBufsOrig.length := hInLen ▸ hi
    rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi']
    obtain ⟨hB, hM⟩ := hInRel i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')
    exact congrArg some (bufRel_readMathBuf hH hB hM)
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]; rfl

private theorem cb_pres_of_post {opSpec : OpSpec} {inBs outBs : List BufferVal}
    {scalars : List Int} {h h' : Heap} (hPost : CallbackPost opSpec inBs outBs scalars h h') :
    ∀ id a, h.get? id = some a →
      ∃ a', h'.get? id = some a' ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
        a'.storage = a.storage ∧ a'.alive = a.alive ∧
        ∀ key, ¬ CellInWrittenRegion outBs id a.dims key → a'.cells key = a.cells key := fun id a ha => by
  by_cases hMem : id ∈ outBs.filterMap BufferVal.allocId?
  · obtain ⟨ob, hob, hBk⟩ := mem_filterMap_allocId?_iff.mp hMem; exact hPost.2.1 ob id a hob hBk ha
  · exact ⟨a, hPost.2.2 id a hMem ha, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩

private theorem cb_readCell_of_post {opSpec : OpSpec} {inBs outBs : List BufferVal}
    {scalars : List Int} {h h' : Heap} (hPost : CallbackPost opSpec inBs outBs scalars h h')
    {j : Nat} {ob : BufferVal} {id : AllocId} {a' : Alloc} {c : Coord}
    (hj : outBs[j]? = some ob) (hBk : ob.backing = .alloc id) (hNe : ob.isEmpty = false)
    (hC : ob.ContainsCoord c) (hG' : h'.get? id = some a') (hAl : a'.alive = true) :
    a'.cells (foldCoord a'.dims (ob.toAllocCoord c)) = opSpec scalars (inBs.map (readMathBuf h)) j c := by
  have hNull : ob.isNull = false := by simp [BufferVal.isNull, hBk, BufBacking.isNone]
  rw [← hPost.1 j ob hj hNull hNe c hC]
  simp [Heap.readBuf, containsCoord_of_ContainsCoord hC, hBk, hG', hAl, Alloc.read]

section CallbackTransport
variable {n₀ : Nat} {φIn φOut : AllocId → Option AllocId} {maskIn maskOut : AllocId → Coord → Prop}

private theorem heapRel_of_callbackPost {hOpt hOpt' hOrig hOrig' : Heap} {opSpec : OpSpec}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal} {scalars : List Int}
    (hH : HeapRel n₀ φIn maskIn hOpt hOrig)
    (hInMathEq : inBufsOpt.map (readMathBuf hOpt) = inBufsOrig.map (readMathBuf hOrig))
    (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φOut b1 b2)
    (hOutInitLive : ∀ ob ∈ outBufsOpt, ∀ id a, ob.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
    (hInitOut : ∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k))
    (hDomOut : ∀ id1 id2, φOut id1 = some id2 → id1.id < hOpt.allocs.length ∧ id2.id < hOrig.allocs.length)
    (hInjOut : ∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1)
    (hFreshOut : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, maskOut id k)
    (hCompatOut : ∀ id1 id2 a1 a2, φOut id1 = some id2 → hOpt.get? id1 = some a1 → hOrig.get? id2 = some a2 →
      AllocCompat a1 a2 ∧ (a1.alive = true → ∀ k, maskOut id1 k → ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k))
    (hPostOpt : CallbackPost opSpec inBufsOpt outBufsOpt scalars hOpt hOpt')
    (hPostOrig : CallbackPost opSpec inBufsOrig outBufsOrig scalars hOrig hOrig')
    (hOrigDeadInit : ∀ id a, id.id < n₀ → hOrig.get? id = some a → a.alive = false → hOrig'.get? id = some a) :
    HeapRel n₀ φOut maskOut hOpt' hOrig' ∧ HeapMetaPreserved hOpt hOpt' ∧ HeapMetaPreserved hOrig hOrig' := by
  have hOptPres := cb_pres_of_post hPostOpt; have hOrigPres := cb_pres_of_post hPostOrig
  have hMetaOpt : HeapMetaPreserved hOpt hOpt' := fun id a ha => by
    obtain ⟨a', ha', hd, he, hs, hal, _⟩ := hOptPres id a ha; exact ⟨a', ha', hd, he, hs, hal⟩
  have hMetaOrig : HeapMetaPreserved hOrig hOrig' := fun id a ha => by
    obtain ⟨a', ha', hd, he, hs, hal, _⟩ := hOrigPres id a ha; exact ⟨a', ha', hd, he, hs, hal⟩
  have hLenOptLe := heapMetaPreserved_length_le hMetaOpt; have hLenOrigLe := heapMetaPreserved_length_le hMetaOrig
  have hAllocRel : ∀ id1 id2 a1' a2', φOut id1 = some id2 → hOpt'.get? id1 = some a1' → hOrig'.get? id2 = some a2' →
      AllocCompat a1' a2' ∧ (a1'.alive = true → ∀ k, maskOut id1 k → a1'.cells k = a2'.cells k) := by
    intro id1 id2 a1' a2' hφ hg1' hg2'
    obtain ⟨hLt1, hLt2⟩ := hDomOut id1 id2 hφ
    have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
    have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
    obtain ⟨hComp, hCellsOld⟩ := hCompatOut id1 id2 _ _ hφ hG1 hG2
    obtain ⟨a1'', ha1'', hD1, hE1, hS1, hA1, hU1⟩ := hOptPres id1 _ hG1
    obtain ⟨a2'', ha2'', hD2, hE2, hS2, hA2, hU2⟩ := hOrigPres id2 _ hG2
    cases Option.some.inj (hg1'.symm.trans ha1''); cases Option.some.inj (hg2'.symm.trans ha2'')
    refine ⟨⟨by rw [hE1, hE2, hComp.1], by rw [hS1, hS2, hComp.2.1],
      by rw [hA1, hA2, hComp.2.2.1], by rw [hD1, hD2]; exact hComp.2.2.2⟩, fun hAl1' k hk => ?_⟩
    have hAl1 : hOpt.allocs[id1.id].alive = true := hA1 ▸ hAl1'
    have hAl2' : a2'.alive = true := hA2.trans (hComp.2.2.1 ▸ hAl1)
    by_cases hW1 : CellInWrittenRegion outBufsOpt id1 hOpt.allocs[id1.id].dims k
    · rcases hW1 with ⟨ob1, hob1Mem, hBk1, hNe1, c, hC1, hKey1⟩
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob1Mem; have hj' : j < outBufsOrig.length := hOutLen ▸ hj
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
      have hV1 := cb_readCell_of_post hPostOpt (List.getElem?_eq_getElem hj) hBk1 hNe1 hC1 ha1'' hAl1'
      have hV2 := cb_readCell_of_post hPostOrig (List.getElem?_eq_getElem hj') (bufRel_backing_alloc_right hB hBk1 hφ)
        ((bufRel_isEmpty hB).symm.trans hNe1) ((bufRel_ContainsCoord_iff hB c).mp hC1) ha2'' hAl2'
      exact (congrArg a1'.cells (show foldCoord a1'.dims (outBufsOpt[j].toAllocCoord c) = k by rw [hD1]; exact hKey1).symm).trans
        (hV1.trans (by rw [hInMathEq, ← hV2, show foldCoord a2'.dims (outBufsOrig[j].toAllocCoord c) = k by
          rw [hD2, ← bufRel_toAllocCoord hB c, ← allocCompat_foldCoord_eq hComp]; exact hKey1]))
    · have hW2 : ¬ CellInWrittenRegion outBufsOrig id2 hOrig.allocs[id2.id].dims k := by
        rintro ⟨ob2, hob2Mem, hBk2, hNe2, c, hC2, hKey2⟩
        obtain ⟨j, hj', rfl⟩ := List.getElem_of_mem hob2Mem; have hj : j < outBufsOpt.length := hOutLen.symm ▸ hj'
        have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
        exact hW1 ⟨outBufsOpt[j], List.getElem_mem hj, bufRel_backing_alloc_left hInjOut hB hBk2 hφ,
          (bufRel_isEmpty hB).trans hNe2, c, (bufRel_ContainsCoord_iff hB c).mpr hC2,
          by rw [bufRel_toAllocCoord hB c, allocCompat_foldCoord_eq hComp]; exact hKey2⟩
      rw [hU1 k hW1, hU2 k hW2]; exact hCellsOld hAl1 k hk hW1
  refine ⟨{ n0_le_opt := Nat.le_trans hH.n0_le_opt hLenOptLe, n0_le_orig := Nat.le_trans hH.n0_le_orig hLenOrigLe
            init_fixed := fun id hid => by
              obtain ⟨hφId, hMaskId⟩ := hInitOut id hid; obtain ⟨_, _, hOldEq⟩ := hH.init_fixed id hid
              refine ⟨hφId, hMaskId, ?_⟩
              have hLt1 := Nat.lt_of_lt_of_le hid hH.n0_le_opt; have hLt2 := Nat.lt_of_lt_of_le hid hH.n0_le_orig
              have hG1 : hOpt.get? id = some hOpt.allocs[id.id] := List.getElem?_eq_getElem hLt1
              have hG2 : hOrig.get? id = some hOrig.allocs[id.id] := List.getElem?_eq_getElem hLt2
              have hAInit := Option.some.inj (hG1.symm.trans (hOldEq.trans hG2))
              obtain ⟨a1', ha1', hD1, hE1, hS1, hA1, _⟩ := hOptPres id _ hG1
              obtain ⟨a2', ha2', hD2, hE2, hS2, hA2, _⟩ := hOrigPres id _ hG2
              rw [ha1', ha2', Option.some.injEq]
              obtain ⟨_, hCells⟩ := hAllocRel id id a1' a2' hφId ha1' ha2'
              have hCellsEq : a1'.cells = a2'.cells := by
                cases hAl : a1'.alive with
                | true => funext k; exact hCells hAl k (hMaskId k)
                | false =>
                  have hAlOld : hOpt.allocs[id.id].alive = false := by rw [← hA1, hAl]
                  have hNotMem1 : id ∉ outBufsOpt.filterMap BufferVal.allocId? := fun hm => by
                    obtain ⟨ob, hob, hBk⟩ := mem_filterMap_allocId?_iff.mp hm
                    exact Bool.false_ne_true (hAlOld.symm.trans (hOutInitLive ob hob id _ hBk hid hG1))
                  rw [Option.some.inj (ha1'.symm.trans (hPostOpt.2.2 id _ hNotMem1 hG1)),
                    Option.some.inj (ha2'.symm.trans (hOrigDeadInit id _ hid hG2 (by rw [← hAInit, hAlOld]))), hAInit]
              cases a1'; cases a2'; simp_all
            dom_lt := fun i1 i2 hφ => let ⟨h1, h2⟩ := hDomOut i1 i2 hφ
              ⟨Nat.lt_of_lt_of_le h1 hLenOptLe, Nat.lt_of_lt_of_le h2 hLenOrigLe⟩
            inj := hInjOut
            mask_fresh := fun id hid k => hFreshOut id (Nat.le_trans hLenOptLe hid) k
            alloc_rel := hAllocRel }, hMetaOpt, hMetaOrig⟩

/-- Unified soundness transport for `callStmt`: given a runtime callback `cb` matching `opSpec`
    succeeding on `hOpt`, produces `cbSpec opSpec` succeeding on `hOrig` and preserving `HeapRel`
    from `(φIn, maskIn)` to `(φOut, maskOut)`. -/
theorem cbSpec_step_of_rel {hOpt hOpt' hOrig : Heap} {opSpec : OpSpec} {cb : RuntimeCallback}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal} {scalars : List Int}
    (hH : HeapRel n₀ φIn maskIn hOpt hOrig) (hMatch : CallbackMatchesSpec cb opSpec)
    (hCb : cb inBufsOpt outBufsOpt scalars hOpt = .ok hOpt')
    (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 →
      BufRel φIn b1 b2 ∧ BufMaskOk maskIn hOpt b1)
    (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φOut b1 b2)
    (hOutInitLive : ∀ ob ∈ outBufsOpt, ∀ id a,
      ob.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
    (hInitOut : ∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k))
    (hDomOut : ∀ id1 id2, φOut id1 = some id2 → id1.id < hOpt.allocs.length ∧ id2.id < hOrig.allocs.length)
    (hInjOut : ∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1)
    (hFreshOut : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, maskOut id k)
    (hCompatOut : ∀ id1 id2 a1 a2, φOut id1 = some id2 → hOpt.get? id1 = some a1 → hOrig.get? id2 = some a2 →
      AllocCompat a1 a2 ∧ (a1.alive = true → ∀ k, maskOut id1 k →
        ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k)) :
    ∃ hOrig' : Heap,
      cbSpec opSpec inBufsOrig outBufsOrig scalars hOrig = .ok hOrig' ∧
      HeapRel n₀ φOut maskOut hOpt' hOrig' ∧ HeapMetaPreserved hOpt hOpt' ∧ HeapMetaPreserved hOrig hOrig' := by
  have hPostOpt : CallbackPost opSpec inBufsOpt outBufsOpt scalars hOpt hOpt' := hMatch _ _ _ _ _ hCb
  have hInMathEq := inMath_eq_of_rel hH hInLen hInRel; have hOptPres := cb_pres_of_post hPostOpt
  let hOrig' := applySpecWrites opSpec inBufsOrig outBufsOrig scalars hOrig
  have hGet := applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig
  have hNoWrite (id2 : AllocId) (dims2 : List DimVal) (key : Coord) (h : ¬ CellInWrittenRegion outBufsOrig id2 dims2 key) :
      ¬ ∃ (j : Nat) (ob' : BufferVal) (c : Coord), outBufsOrig[j]? = some ob' ∧ ob'.backing = .alloc id2 ∧
        ob'.isEmpty = false ∧ ob'.ContainsCoord c ∧ foldCoord dims2 (ob'.toAllocCoord c) = key :=
    fun ⟨_, ob', c, hj, hBk, hNe, hC, hKey⟩ => h ⟨ob', List.mem_of_getElem? hj, hBk, hNe, c, hC, hKey⟩
  have hPostOrig : CallbackPost opSpec inBufsOrig outBufsOrig scalars hOrig hOrig' := by
    refine ⟨?_, ?_, ?_⟩
    · intro j ob2 hj2 hNull2 hNe2 c hC2
      have hj : j < outBufsOpt.length := hOutLen.symm ▸ (List.getElem?_eq_some_iff.mp hj2).1
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) hj2
      have hSpec1 := hPostOpt.1 j _ (List.getElem?_eq_getElem hj) ((bufRel_isNull hB).trans hNull2)
        ((bufRel_isEmpty hB).trans hNe2) c ((bufRel_ContainsCoord_iff hB c).mpr hC2)
      rw [hInMathEq] at hSpec1; have hCont2 := containsCoord_of_ContainsCoord hC2; have hBack := hB.2.2.2
      cases hb2 : ob2.backing with
      | none => simp [BufferVal.isNull, hb2, BufBacking.isNone] at hNull2
      | const _ =>
        cases hb1 : outBufsOpt[j].backing <;> simp [hb1, hb2, BackingRel] at hBack
        subst hBack; rw [← hSpec1]; unfold Heap.readBuf
        rw [bufRel_containsCoord hB c, bufRel_toAllocCoord hB c, hCont2, hb1, hb2]
      | alloc id2 =>
        cases hb1 : outBufsOpt[j].backing <;> simp [hb1, hb2, BackingRel] at hBack; rename_i id1
        obtain ⟨hLt1, hLt2⟩ := hDomOut id1 id2 hBack
        have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
        have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
        obtain ⟨hComp, _⟩ := hCompatOut id1 id2 _ _ hBack hG1 hG2
        obtain ⟨a1', ha1', hD1', _, _, hAl1', _⟩ := hOptPres id1 _ hG1
        unfold Heap.readBuf; simp only [hCont2, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hb2]
        rw [show hOrig'.get? id2 = _ from hGet id2, hG2, Option.map_some]
        cases hAl2 : hOrig.allocs[id2.id].alive with
        | false =>
          have hAl1 : a1'.alive = false := by rw [hAl1', hComp.2.2.1, hAl2]
          simp only [Bool.false_eq_true, ↓reduceIte]; rw [← hSpec1]
          unfold Heap.readBuf; rw [bufRel_containsCoord hB c, hCont2]; simp [hb1, ha1', hAl1, hAl2]
        | true =>
          have hAl1 : a1'.alive = true := by rw [hAl1', hComp.2.2.1, hAl2]
          simp only [↓reduceIte, Alloc.read]
          have hEx : ∃ (j' : Nat) (ob' : BufferVal) (c' : Coord), outBufsOrig[j']? = some ob' ∧ ob'.backing = .alloc id2 ∧
              ob'.isEmpty = false ∧ ob'.ContainsCoord c' ∧
              foldCoord hOrig.allocs[id2.id].dims (ob'.toAllocCoord c') = foldCoord hOrig.allocs[id2.id].dims (ob2.toAllocCoord c) :=
            ⟨j, ob2, c, hj2, hb2, hNe2, hC2, rfl⟩
          simp only [hEx, ↓reduceDIte]
          rcases hEx.choose_spec.choose_spec.choose_spec with ⟨hjW, hBkW, hNeW, hCW, hKeyW⟩
          have hjWOpt : hEx.choose < outBufsOpt.length := hOutLen.symm ▸ (List.getElem?_eq_some_iff.mp hjW).1
          have hBW := hOutRel hEx.choose _ _ (List.getElem?_eq_getElem hjWOpt) hjW
          have hValW := cb_readCell_of_post hPostOpt (List.getElem?_eq_getElem hjWOpt)
            (bufRel_backing_alloc_left hInjOut hBW hBkW hBack) ((bufRel_isEmpty hBW).trans hNeW)
            ((bufRel_ContainsCoord_iff hBW _).mpr hCW) ha1' hAl1
          have hValJ := cb_readCell_of_post hPostOpt (List.getElem?_eq_getElem hj) hb1
            ((bufRel_isEmpty hB).trans hNe2) ((bufRel_ContainsCoord_iff hB c).mpr hC2) ha1' hAl1
          rw [hInMathEq] at hValW hValJ; rw [← hValW, ← hValJ]; congr 1
          rw [hD1', allocCompat_foldCoord_eq hComp, allocCompat_foldCoord_eq hComp,
            bufRel_toAllocCoord hBW, bufRel_toAllocCoord hB]; exact hKeyW
    · intro _ id2 a2 _ _ ha2
      have hG2' : hOrig'.get? id2 = _ := hGet id2; rw [ha2, Option.map_some] at hG2'
      cases hAl : a2.alive with
      | false => simp only [hAl, Bool.false_eq_true, ↓reduceIte] at hG2'; exact ⟨a2, hG2', rfl, rfl, rfl, hAl, fun _ _ => rfl⟩
      | true =>
        simp only [hAl, ↓reduceIte] at hG2'
        exact ⟨_, hG2', rfl, rfl, rfl, by simp, fun key hNotW => by simp only [hNoWrite id2 a2.dims key hNotW, ↓reduceDIte]⟩
    · intro id2 a2 hNotMem ha2
      rw [show hOrig'.get? id2 = _ from hGet id2, ha2, Option.map_some, Option.some.injEq]
      cases hAl : a2.alive with
      | false => rfl
      | true =>
        rcases a2 with ⟨d2, e2, s2, al2, cs2⟩; dsimp only at hAl; subst hAl
        simp only [↓reduceIte, Alloc.mk.injEq, true_and]; funext key
        simp only [hNoWrite id2 d2 key (fun ⟨ob', hob, hBk, _⟩ => hNotMem (mem_filterMap_allocId?_iff.mpr ⟨ob', hob, hBk⟩)), ↓reduceDIte]
  obtain ⟨hH', hMetaOpt, hMetaOrig⟩ := heapRel_of_callbackPost hH hInMathEq hOutLen hOutRel
    hOutInitLive hInitOut hDomOut hInjOut hFreshOut hCompatOut hPostOpt hPostOrig
    fun id a _ ha hAl => by rw [show hOrig'.get? id = _ from hGet id, ha]; simp [hAl]
  exact ⟨hOrig', by unfold cbSpec; simp [hOrig', hPostOrig], hH', hMetaOpt, hMetaOrig⟩

/-- Unified completeness transport for `callStmt`: given `ValidCallArgs` and `opSpec` definedness
    on `hOrig`, proves `ValidCallArgs` on `hOpt`, invokes `CallbackTotalOnValid`, and transports
    `HeapRel` across both callbacks. -/
theorem cb_valid_step_of_rel {hOpt hOrig hOrig' : Heap} {f : Func} {attrs : CallAttrs}
    {opSpec : OpSpec} {cb : RuntimeCallback}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal} {scalars : List Int}
    (hH : HeapRel n₀ φIn maskIn hOpt hOrig) (hMatch : CallbackMatchesSpec cb opSpec)
    (hTotal : CallbackTotalOnValid f attrs cb opSpec)
    (hCbOrig : cb inBufsOrig outBufsOrig scalars hOrig = .ok hOrig')
    (hValOrig : ValidCallArgs f attrs inBufsOrig outBufsOrig hOrig)
    (hDefOrig : ∀ (j : Nat) (ob : BufferVal), outBufsOrig[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufsOrig.map (readMathBuf hOrig)) j c).isSome)
    (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 →
      BufRel φIn b1 b2 ∧ BufMaskOk maskIn hOpt b1)
    (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φOut b1 b2)
    (hInPlaceOk : ∀ (i j : Nat) (ib ob : BufferVal) (id : AllocId),
      inBufsOpt[i]? = some ib → outBufsOpt[j]? = some ob → ib.isEmpty = false → ob.isEmpty = false →
      ib.backing = .alloc id → ob.backing = .alloc id → attrs.allowsInPlace j i f.inputs.length = true)
    (hOutInitLive : ∀ ob ∈ outBufsOpt, ∀ id a,
      ob.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
    (hInitOut : ∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k))
    (hDomOut : ∀ id1 id2, φOut id1 = some id2 → id1.id < hOpt.allocs.length ∧ id2.id < hOrig.allocs.length)
    (hInjOut : ∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1)
    (hFreshOut : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, maskOut id k)
    (hCompatOut : ∀ id1 id2 a1 a2, φOut id1 = some id2 → hOpt.get? id1 = some a1 → hOrig.get? id2 = some a2 →
      AllocCompat a1 a2 ∧ (a1.alive = true → ∀ k, maskOut id1 k →
        ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k)) :
    ∃ hOpt' : Heap,
      cb inBufsOpt outBufsOpt scalars hOpt = .ok hOpt' ∧ ValidCallArgs f attrs inBufsOpt outBufsOpt hOpt ∧
      (∀ (j : Nat) (ob : BufferVal), outBufsOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
        ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome) ∧
      HeapRel n₀ φOut maskOut hOpt' hOrig' ∧ HeapMetaPreserved hOpt hOpt' ∧ HeapMetaPreserved hOrig hOrig' := by
  have hInMathEq := inMath_eq_of_rel hH hInLen hInRel
  have hLiveOfRel : ∀ (φ : AllocId → Option AllocId) (bs1 bs2 : List BufferVal), bs1.length = bs2.length →
      (∀ i b1 b2, bs1[i]? = some b1 → bs2[i]? = some b2 → BufRel φ b1 b2) →
      (∀ id1 id2, φ id1 = some id2 → id1.id < hOpt.allocs.length ∧ id2.id < hOrig.allocs.length) →
      (∀ id1 id2 a1 a2, φ id1 = some id2 → hOpt.get? id1 = some a1 → hOrig.get? id2 = some a2 → AllocCompat a1 a2) →
      (∀ b ∈ bs2, ∀ id, b.backing = .alloc id → hOrig.isLive id = true) →
      ∀ b ∈ bs1, ∀ id, b.backing = .alloc id → hOpt.isLive id = true := fun φ bs1 bs2 hL hR hD hC hLv b hb id1 hBk1 => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hb; have hi' := hL ▸ hi
    obtain ⟨id2, hBk2, hφ⟩ := bufRel_backing_alloc_exists (hR i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')) hBk1
    obtain ⟨hLt1, hLt2⟩ := hD id1 id2 hφ
    have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
    have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
    have hLv2 := hLv _ (List.getElem_mem hi') id2 hBk2
    unfold Heap.isLive at hLv2 ⊢; simp [hG1, hG2, (hC id1 id2 _ _ hφ hG1 hG2).2.2.1] at hLv2 ⊢; exact hLv2
  have hValOpt : ValidCallArgs f attrs inBufsOpt outBufsOpt hOpt := by
    rcases hValOrig with ⟨hIL, hOL, hInL, hOutL, hNSA, hOutDisj, _⟩
    refine ⟨hInLen.trans hIL, hOutLen.trans hOL,
      hLiveOfRel φIn inBufsOpt inBufsOrig hInLen (fun i b1 b2 h1 h2 => (hInRel i b1 b2 h1 h2).1)
        hH.dom_lt (fun i1 i2 a1 a2 hφ g1 g2 => (hH.alloc_rel i1 i2 a1 a2 hφ g1 g2).1) hInL,
      hLiveOfRel φOut outBufsOpt outBufsOrig hOutLen hOutRel
        hDomOut (fun i1 i2 a1 a2 hφ g1 g2 => (hCompatOut i1 i2 a1 a2 hφ g1 g2).1) hOutL,
      ?_, ?_, hInPlaceOk⟩
    · intro b hb; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hb; have hj' : j < outBufsOrig.length := hOutLen ▸ hj
      simpa [NonSelfAliased, (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')).2.1]
        using hNSA _ (List.getElem_mem hj')
    · intro j1 j2 o1 o2 id1 hne hj1 hj2 hNe1 hNe2 hBk1 hBk2
      have hlt1 : j1 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
      have hlt2 : j2 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj2).1
      have hB1 := hOutRel j1 _ _ hj1 (List.getElem?_eq_getElem hlt1)
      have hB2 := hOutRel j2 _ _ hj2 (List.getElem?_eq_getElem hlt2)
      obtain ⟨id2a, hb1', hφ1⟩ := bufRel_backing_alloc_exists hB1 hBk1
      obtain ⟨id2b, hb2', hφ2⟩ := bufRel_backing_alloc_exists hB2 hBk2
      cases Option.some.inj (hφ1.symm.trans hφ2)
      exact hOutDisj j1 j2 _ _ id2a hne (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
        ((bufRel_isEmpty hB1).symm.trans hNe1) ((bufRel_isEmpty hB2).symm.trans hNe2) hb1' hb2'
  have hDefOpt : ∀ (j : Nat) (ob : BufferVal), outBufsOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome := fun j ob1 hj1 hNull1 hNe1 c hC1 => by
    rw [hInMathEq]; have hj' : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
    have hB := hOutRel j _ _ hj1 (List.getElem?_eq_getElem hj')
    exact hDefOrig j _ (List.getElem?_eq_getElem hj') ((bufRel_isNull hB).symm.trans hNull1)
      ((bufRel_isEmpty hB).symm.trans hNe1) c ((bufRel_ContainsCoord_iff hB c).mp hC1)
  obtain ⟨hOpt', hCbOpt⟩ := hTotal inBufsOpt outBufsOpt scalars hOpt hValOpt hDefOpt
  have hPostOrig := hMatch inBufsOrig outBufsOrig scalars hOrig hOrig' hCbOrig
  obtain ⟨hH', hMetaOpt, hMetaOrig⟩ := heapRel_of_callbackPost hH hInMathEq hOutLen hOutRel
    hOutInitLive hInitOut hDomOut hInjOut hFreshOut hCompatOut (hMatch _ _ _ _ _ hCbOpt) hPostOrig
    fun id a _ hG2 hAl => hPostOrig.2.2 id a (fun hm => by
      obtain ⟨ob, hob, hBk⟩ := mem_filterMap_allocId?_iff.mp hm
      have hLv := hValOrig.2.2.2.1 ob hob id hBk; simp [Heap.isLive, hG2, hAl] at hLv) hG2
  exact ⟨hOpt', hCbOpt, hValOpt, hDefOpt, hH', hMetaOpt, hMetaOrig⟩

end CallbackTransport

end Slinky.Builder
