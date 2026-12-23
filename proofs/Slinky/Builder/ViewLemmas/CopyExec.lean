/-
Heap.writeBuf, Box.allCoords, execCopyStmt, bindOutputCoords, and unslicedDim helpers.
-/

module

public import Slinky.Builder.ViewLemmas.Basic

@[expose] public section

namespace Slinky.Builder

/-! ### `Heap.writeBuf` & `execCopyStmt` Exact Lemmas -/

private theorem readBuf_of_alloc {h : Heap} {b : BufferVal} {id : AllocId} {a : Alloc} {c : Coord}
    (hCont : b.ContainsCoord c) (hBack : b.backing = .alloc id)
    (hGet : h.get? id = some a) (hAl : a.alive = true) :
    h.readBuf b c = a.cells (foldCoord a.dims (b.toAllocCoord c)) := by
  simp [Heap.readBuf, (containsCoord_iff b c).mpr hCont, hBack, hGet, hAl, Alloc.read]

private theorem writeBuf_eq_some_inv {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hW : h.writeBuf b c v = some h') :
    ∃ id a, b.ContainsCoord c ∧ b.backing = .alloc id ∧ h.get? id = some a ∧ a.alive = true ∧
      h' = ⟨h.allocs.set id.id (a.write (b.toAllocCoord c) v)⟩ := by
  unfold Heap.writeBuf at hW; split at hW <;> [simp at hW; skip]
  rename_i hCont; cases hbk : b.backing with | none | const _ => simp [hbk] at hW | alloc id =>
  rw [hbk] at hW; cases hg : h.get? id with | none => simp [hg] at hW | some a =>
  simp only [hg] at hW; split at hW <;> [skip; simp at hW]
  cases hW; exact ⟨id, a, (containsCoord_iff b c).mp (by simpa using hCont), rfl, hg, ‹_›, rfl⟩

private theorem writeBuf_sameOutside {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hW : h.writeBuf b c v = some h') : Heap.SameOutside b.allocId?.toList h h' := by
  obtain ⟨id, _, _, hbk, _, _, rfl⟩ := writeBuf_eq_some_inv hW
  intro id' a' hnot hget'
  have hne : id.id ≠ id'.id := fun h => hnot (by simp [BufferVal.allocId?, BufBacking.allocId?, hbk]; var_omega)
  simpa [Heap.get?, List.getElem?_set_ne hne] using hget'

theorem writeBuf_ok_props {h h' : Heap} {b : BufferVal} {id : AllocId} {a : Alloc}
    {c : Coord} {v : Val}
    (hBack : b.backing = .alloc id) (hGet : h.get? id = some a) (hAlive : a.alive = true)
    (hCont : b.ContainsCoord c)
    (hW : h.writeBuf b c v = some h') :
    Heap.SameOutside [id] h h' ∧
    h'.get? id = some (a.write (b.toAllocCoord c) v) ∧
    h'.readBuf b c = some v ∧
    (∀ key : Coord, key ≠ foldCoord a.dims (b.toAllocCoord c) →
      (a.write (b.toAllocCoord c) v).cells key = a.cells key) := by
  obtain ⟨id', a', _, hbk', hg', _, rfl⟩ := writeBuf_eq_some_inv hW
  rw [hBack] at hbk'; cases hbk'; rw [hGet] at hg'; cases hg'
  have hGetId : (Heap.mk (h.allocs.set id.id (a.write (b.toAllocCoord c) v))).get? id =
      some (a.write (b.toAllocCoord c) v) := by
    simp [Heap.get?, List.getElem?_set_self (List.getElem?_eq_some_iff.mp hGet).1]
  exact ⟨fun id'' a'' hne hget' => by
      have hneId : id.id ≠ id''.id := fun h => hne (by simp; var_omega)
      simpa [Heap.get?, List.getElem?_set_ne hneId] using hget',
    hGetId, by rw [readBuf_of_alloc hCont hBack hGetId hAlive]; simp [Alloc.write], fun _ hne => by simp [Alloc.write, hne]⟩

theorem writeBuf_exists {h : Heap} {b : BufferVal} {id : AllocId} {a : Alloc}
    {c : Coord} {v : Val}
    (hBack : b.backing = .alloc id) (hGet : h.get? id = some a) (hAlive : a.alive = true)
    (hCont : b.ContainsCoord c) :
    ∃ h', h.writeBuf b c v = some h' := by
  unfold Heap.writeBuf; rw [(containsCoord_iff b c).mpr hCont, hBack]; simp [hGet, hAlive]

theorem bindOutputCoords_congr (env : Env) (dims : List Var) {c₁ c₂ : Coord}
    (h : ∀ i < dims.length, c₁.getD i 0 = c₂.getD i 0) :
    bindOutputCoords env dims c₁ = bindOutputCoords env dims c₂ := by
  suffices ∀ (off : Nat) (ds : List Var) (e : Env),
      (∀ i < ds.length, c₁.getD (off + i) 0 = c₂.getD (off + i) 0) →
      (ds.zipIdx off).foldl (fun e' (v, i) => e'.set v (.int (c₁.getD i 0))) e =
      (ds.zipIdx off).foldl (fun e' (v, i) => e'.set v (.int (c₂.getD i 0))) e from
    this 0 dims env (by simpa using h)
  intro off ds; induction ds generalizing off with
  | nil => intro _ _; rfl
  | cons v rest ih =>
    intro e he
    simp only [List.zipIdx_cons, List.foldl_cons, show c₁.getD off 0 = c₂.getD off 0 by simpa using he 0 (by simp)]
    exact ih (off + 1) _ fun i hi => by simpa [Nat.add_assoc, Nat.add_comm 1 i] using he (i + 1) (by simp; omega)

theorem evalIntExprList_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {es : List Expr} {ns : List Int}
    (hPure : isPureExprList es = true) :
    evalIntExprList fnEnv td env st es = .ok (ns, st') ↔
      es.mapM (evalPureInt fnEnv env) = .ok ns ∧ st' = st := by
  induction es generalizing ns st' with
  | nil => simp only [evalIntExprList, List.mapM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq]; grind
  | cons e rest ih =>
    simp only [isPureExprList, Bool.and_eq_true] at hPure
    simp only [evalIntExprList, List.mapM_cons, evalExpr_eq_evalPureExpr hPure.1]
    cases he : evalPureExpr fnEnv env e with
    | error _ => simp [evalPureInt, he, bind, Except.bind, Except.map]
    | ok v => cases v with
      | buf _ | ptr _ | task _ => simp [evalPureInt, he, bind, Except.bind, Except.map]
      | int n =>
        have hp : evalPureInt fnEnv env e = .ok n := by simp [evalPureInt, he, bind, Except.bind]
        simp only [hp, Except.map, bind_except_eq_ok, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, exists_eq_left']
        exact ⟨fun ⟨⟨ms, _⟩, hR, h1, h2⟩ => let ⟨hM, hEq⟩ := (ih hPure.2).mp hR; ⟨⟨ms, hM, h1⟩, h2 ▸ hEq⟩,
               fun ⟨⟨ms, hM, h1⟩, h2⟩ => ⟨(ms, st), (ih hPure.2).mpr ⟨hM, rfl⟩, h1, h2.symm⟩⟩

/-! ### `Box.allCoords` Uniqueness & `execCopyStmt` Exact Lemmas -/

theorem nodup_map_of_inj {α β : Type} {f : α → β} (hinj : ∀ a b, f a = f b → a = b)
    {l : List α} (hnd : l.Nodup) : (l.map f).Nodup :=
  hnd.map hinj

theorem interval_elements_nodup (iv : Interval) : iv.elements.Nodup := by
  unfold Interval.elements; split <;> [exact nodup_map_of_inj (fun _ _ h => by omega) List.nodup_range; exact List.nodup_nil]

theorem box_allCoords_nodup : ∀ (box : Box), (Box.allCoords box).Nodup
  | [] => by simp [Box.allCoords]
  | iv :: rest => by
    simp only [Box.allCoords]
    refine List.nodup_flatMap.mpr
      ⟨fun _ _ => nodup_map_of_inj (fun _ _ h => (List.cons.inj h).2) (box_allCoords_nodup rest), ?_⟩
    exact (interval_elements_nodup iv).imp fun {a b} hne x hx1 hx2 => by
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx1; obtain ⟨_, _, hEq⟩ := List.mem_map.mp hx2
      exact hne (List.cons.inj hEq).1.symm

theorem writeBuf_allocs_length {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hW : h.writeBuf b c v = some h') : h'.allocs.length = h.allocs.length := by
  obtain ⟨_, _, _, _, _, _, rfl⟩ := writeBuf_eq_some_inv hW; simp

theorem readBuf_eq_of_sameOutside_len {h₀ h₁ : Heap} {dstId : AllocId} {b : BufferVal}
    (hFrame : Heap.SameOutside [dstId] h₀ h₁)
    (hLen : h₁.allocs.length = h₀.allocs.length)
    (hne : b.backing ≠ .alloc dstId) (c : Coord) :
    h₁.readBuf b c = h₀.readBuf b c := by
  unfold Heap.readBuf; split
  · rfl
  · cases hb : b.backing with | none | const _ => rfl | alloc id =>
    cases hg : h₀.get? id with
    | none => simp [hg, show h₁.get? id = none from List.getElem?_eq_none (by have := List.getElem?_eq_none_iff.mp hg; omega)]
    | some a => simp [hg, hFrame id a (by simp; exact fun h => hne (h ▸ hb)) hg]

/-- Postcondition for a single destination coordinate `c` in `execCopyStmt_sound`. -/
def CopyCellPost (st st' : RuntimeState) (srcBuf dstBuf : BufferVal)
    (padBuf? : Option BufferVal) (c cCanon cSrc : Coord) : Prop :=
  if !srcBuf.isNull && srcBuf.containsCoord cSrc then
    ∃ v, st.heap.readBuf srcBuf cSrc = some v ∧ st'.heap.readBuf dstBuf c = some v
  else
    match padBuf? with
    | some padBuf =>
      (!padBuf.isNull && padBuf.containsCoord cCanon) = true ∧
      ∃ v, st.heap.readBuf padBuf cCanon = some v ∧ st'.heap.readBuf dstBuf c = some v
    | none =>
      st'.heap.readBuf dstBuf c = st.heap.readBuf dstBuf c

section CopyStep

variable (fnEnv : PureExprEnv) (td : TaskId → Bool) (env : Env)
  (srcBuf dstBuf : BufferVal) (srcX : List Expr) (dstX : List Var) (padBuf? : Option BufferVal)

private def copyStep (curSt : RuntimeState) (c : Coord) : Except EvalError RuntimeState := do
  let (cSrc, st₁) ← evalIntExprList fnEnv td (bindOutputCoords env dstX c) curSt srcX
  if !srcBuf.isNull && srcBuf.containsCoord cSrc then
    match st₁.heap.readBuf srcBuf cSrc with
    | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
    | none => .error .outOfBounds
  else
    match padBuf? with
    | some padBuf =>
      if !padBuf.isNull && padBuf.containsCoord c then
        match st₁.heap.readBuf padBuf c with
        | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else .error .outOfBounds
    | none => .ok st₁

private theorem copyStep_ok_inv {s0 sNext : RuntimeState} {c : Coord}
    (hPure : isPureExprList srcX = true)
    (hStep : copyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? s0 c = .ok sNext) :
    ∃ cSrc, srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c)) = .ok cSrc ∧
      (((!srcBuf.isNull && srcBuf.containsCoord cSrc) = true ∧
        ∃ v h', s0.heap.readBuf srcBuf cSrc = some v ∧ s0.heap.writeBuf dstBuf c v = some h' ∧ sNext = { s0 with heap := h' }) ∨
       ((!srcBuf.isNull && srcBuf.containsCoord cSrc) = false ∧
        ((padBuf? = none ∧ sNext = s0) ∨
         ∃ padBuf v h', padBuf? = some padBuf ∧ (!padBuf.isNull && padBuf.containsCoord c) = true ∧
           s0.heap.readBuf padBuf c = some v ∧ s0.heap.writeBuf dstBuf c v = some h' ∧ sNext = { s0 with heap := h' }))) := by
  unfold copyStep at hStep
  obtain ⟨⟨cSrc, st1⟩, hEvR, hStep'⟩ := bind_except_eq_ok.mp hStep
  obtain ⟨hEv, hst1⟩ := (evalIntExprList_of_pure_ok_iff hPure).mp hEvR; subst st1; dsimp only at hStep'
  refine ⟨cSrc, hEv, ?_⟩
  by_cases hInS : (!srcBuf.isNull && srcBuf.containsCoord cSrc) = true
  · simp only [hInS, ↓reduceIte] at hStep'
    split at hStep' <;> [skip; simp at hStep']; split at hStep' <;> [skip; simp at hStep']
    cases hStep'; exact Or.inl ⟨hInS, _, _, ‹_›, ‹_›, rfl⟩
  · simp only [hInS, Bool.false_eq_true, ↓reduceIte] at hStep'
    refine Or.inr ⟨Bool.eq_false_iff.mpr hInS, ?_⟩
    cases padBuf? with
    | none => cases hStep'; exact Or.inl ⟨rfl, rfl⟩
    | some padBuf =>
      by_cases hInP : (!padBuf.isNull && padBuf.containsCoord c) = true
      · simp only [hInP, ↓reduceIte] at hStep'
        split at hStep' <;> [skip; simp at hStep']; split at hStep' <;> [skip; simp at hStep']
        cases hStep'; exact Or.inr ⟨padBuf, _, _, rfl, hInP, ‹_›, ‹_›, rfl⟩
      · simp [hInP] at hStep'

private theorem copyStep_foldlM_pres (hPure : isPureExprList srcX = true) :
    ∀ (coords : List Coord) (s0 s1 : RuntimeState),
      coords.foldlM (copyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?) s0 = .ok s1 →
      s1.sems = s0.sems ∧ s1.trace = s0.trace ∧ s1.nextTraceToken = s0.nextTraceToken ∧
      s1.heap.allocs.length = s0.heap.allocs.length ∧ Heap.SameOutside dstBuf.allocId?.toList s0.heap s1.heap
  | [], s0, s1, h0 => by simp only [List.foldlM_nil] at h0; peel_monad at h0; subst h0; exact ⟨rfl, rfl, rfl, rfl, Heap.sameOutside_refl _ _⟩
  | c :: rest, s0, s1, h0 => by
    rw [List.foldlM_cons] at h0; obtain ⟨sNext, hStep, h0⟩ := bind_except_eq_ok.mp h0
    obtain ⟨h1, h2, h3, h4, h5⟩ := copyStep_foldlM_pres hPure rest sNext s1 h0
    obtain ⟨_, _, hBr⟩ := copyStep_ok_inv fnEnv td env srcBuf dstBuf srcX dstX padBuf? hPure hStep
    rcases hBr with ⟨_, _, _, _, hw, rfl⟩ | ⟨_, ⟨_, rfl⟩ | ⟨_, _, _, _, _, _, hw, rfl⟩⟩
    · exact ⟨h1, h2, h3, h4.trans (writeBuf_allocs_length hw), Heap.sameOutside_trans (writeBuf_sameOutside hw) h5⟩
    · exact ⟨h1, h2, h3, h4, h5⟩
    · exact ⟨h1, h2, h3, h4.trans (writeBuf_allocs_length hw), Heap.sameOutside_trans (writeBuf_sameOutside hw) h5⟩

end CopyStep

/-- **Aliased-safe Soundness of `execCopyStmt`**: generalizes `execCopyStmt_sound` to allow
    `srcBuf.backing = .alloc dstId` when every interior destination coordinate maps to the exact
    same folded storage slot in `a₀` (`foldCoord a₀.dims (srcBuf.toAllocCoord cSrc) = foldCoord a₀.dims (dstBuf.toAllocCoord c)`). -/
theorem execCopyStmt_aliased_sound {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hExec : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st'.sems = st.sems ∧ st'.trace = st.trace ∧ st'.nextTraceToken = st.nextTraceToken ∧
    st'.heap.allocs.length = st.heap.allocs.length ∧
    Heap.SameOutside (dstBuf.allocId?.toList) st.heap st'.heap ∧
    (∀ (dstId : AllocId) (a₀ : Alloc),
      dstBuf.backing = .alloc dstId →
      st.heap.get? dstId = some a₀ →
      a₀.alive = true →
      NonBroadcast dstBuf →
      CoordMapInRange dstBuf →
      InjectiveStorage dstBuf a₀.dims →
      (srcBuf.backing ≠ .alloc dstId ∨
        (srcBuf.backing = .alloc dstId ∧
          ∀ c cSrc, dstBuf.ContainsCoord c →
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX (canonCoord dstBuf.rank c))) = .ok cSrc →
            srcBuf.ContainsCoord cSrc →
            foldCoord a₀.dims (srcBuf.toAllocCoord cSrc) = foldCoord a₀.dims (dstBuf.toAllocCoord c))) →
      (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) →
      ∃ a₁ : Alloc,
        st'.heap.get? dstId = some a₁ ∧
        a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧
        a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
        (∀ key : Coord, ¬ CellInWrittenRegion [dstBuf] dstId a₀.dims key →
          a₁.cells key = a₀.cells key) ∧
        ∀ c : Coord, dstBuf.ContainsCoord c →
          let cCanon := canonCoord dstBuf.rank c
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX cCanon)) = .ok cSrc ∧
            CopyCellPost st st' srcBuf dstBuf padBuf? c cCanon cSrc) := by
  unfold execCopyStmt at hExec
  by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
  · simp only [hSkip, ↓reduceIte, pure, Except.pure, Except.ok.injEq] at hExec; subst hExec
    refine ⟨rfl, rfl, rfl, rfl, Heap.sameOutside_refl _ _, fun dstId a₀ hBack hGet _ hNb _ _ _ _ => ?_⟩
    have hEmp : dstBuf.isEmpty = true :=
      (Bool.or_eq_true _ _ |>.mp hSkip).resolve_right (by simp [BufferVal.isNull, BufBacking.isNone, hBack])
    exact ⟨a₀, hGet, rfl, rfl, rfl, rfl, fun _ _ => rfl, fun c hc => absurd hc ((isEmpty_iff_no_coord hNb).mp hEmp c)⟩
  · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hExec
    obtain ⟨hSems, hTrace, hTok, hLen0, hSO⟩ :=
      copyStep_foldlM_pres fnEnv td env srcBuf dstBuf srcX dstX padBuf? hPureX _ st st' hExec
    refine ⟨hSems, hTrace, hTok, hLen0, hSO, fun dstId a₀ hBack hGet0 hAlive0 hNb hCM hInj hSrcOk hDisjP => ?_⟩
    have hNotEmp : dstBuf.isEmpty = false := by cases he : dstBuf.isEmpty <;> simp [he] at hSkip ⊢
    let P (done : List Coord) (curSt : RuntimeState) : Prop :=
      curSt.heap.allocs.length = st.heap.allocs.length ∧ Heap.SameOutside [dstId] st.heap curSt.heap ∧
      (∀ c' ∈ done, c' ∈ Box.allCoords dstBuf.domain) ∧ ∃ a : Alloc, curSt.heap.get? dstId = some a ∧
        a.dims = a₀.dims ∧ a.elemSize = a₀.elemSize ∧ a.storage = a₀.storage ∧ a.alive = true ∧
        (∀ key : Coord, (∀ c' ∈ done, foldCoord a₀.dims (dstBuf.toAllocCoord c') ≠ key) → a.cells key = a₀.cells key) ∧
        ∀ c' ∈ done, ∃ cSrc, srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c')) = .ok cSrc ∧
          CopyCellPost st curSt srcBuf dstBuf padBuf? c' c' cSrc
    have hDistinctKey : ∀ {c₁ c₂ : Coord}, c₁ ∈ Box.allCoords dstBuf.domain → c₂ ∈ Box.allCoords dstBuf.domain → c₁ ≠ c₂ →
        foldCoord a₀.dims (dstBuf.toAllocCoord c₁) ≠ foldCoord a₀.dims (dstBuf.toAllocCoord c₂) := fun {c₁ c₂} h1 h2 hne hfold => by
      obtain ⟨hl1, hd1⟩ := (Box.mem_allCoords_iff _ _).mp h1; obtain ⟨hl2, hd2⟩ := (Box.mem_allCoords_iff _ _).mp h2
      have hRankDom : dstBuf.domain.length = dstBuf.rank := by simp [BufferVal.domain, BufferVal.rank]
      have hEqD := hInj c₁ c₂ ((containsCoord_iff_domain hNb c₁).mpr hd1) ((containsCoord_iff_domain hNb c₂).mpr hd2) hfold
      exact hne <| List.ext_getElem (by omega) fun i hi1 hi2 => by
        simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using hEqD i (by omega)
    have hFoldInv : ∀ (rem done : List Coord) (s0 s1 : RuntimeState),
        rem.Nodup → (∀ c ∈ rem, c ∈ Box.allCoords dstBuf.domain) → (∀ c ∈ rem, c ∉ done) →
        P done s0 → rem.foldlM (copyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?) s0 = .ok s1 → P (done ++ rem) s1 := by
      intro rem; induction rem with
      | nil => intro done s0 s1 _ _ _ hP h0; simp only [List.foldlM_nil] at h0; peel_monad at h0; subst h0; simpa using hP
      | cons c rest ih =>
        intro done s0 s1 hNd hSub hDisj hP h0
        obtain ⟨hcNotRest, hNdRest⟩ := List.nodup_cons.mp hNd
        have hcInAll := hSub c List.mem_cons_self; have hcNotDone := hDisj c List.mem_cons_self
        have hcCont := (containsCoord_iff_domain hNb c).mpr ((Box.mem_allCoords_iff _ _).mp hcInAll).2
        obtain ⟨hLenS0, hFrameS0, hDoneInAll, a, hGetA, hDimsA, hEsA, hStA, hAlA, hUntouched, hDoneOk⟩ := hP
        rw [List.foldlM_cons] at h0; obtain ⟨sNext, hStep, h0⟩ := bind_except_eq_ok.mp h0
        obtain ⟨cSrc, hEv, hBr⟩ := copyStep_ok_inv fnEnv td env srcBuf dstBuf srcX dstX padBuf? hPureX hStep
        have hDoneMem : ∀ c' ∈ done ++ [c], c' ∈ Box.allCoords dstBuf.domain := fun c' hc' =>
          (List.mem_append.mp hc').elim (hDoneInAll c') (fun hs => by simp at hs; exact hs ▸ hcInAll)
        have hCellSame := hUntouched (foldCoord a₀.dims (dstBuf.toAllocCoord c))
          fun c' hc' => hDistinctKey (hDoneInAll c' hc') hcInAll (fun h => hcNotDone (h ▸ hc'))
        have hLiftWrite : ∀ {v : Val} {h' : Heap}, s0.heap.writeBuf dstBuf c v = some h' →
            (h'.readBuf dstBuf c = some v → CopyCellPost st { s0 with heap := h' } srcBuf dstBuf padBuf? c c cSrc) →
            P (done ++ [c]) { s0 with heap := h' } := fun {v h'} hw hPostC => by
          obtain ⟨hSOw, hGetA', hReadC, hCellsNe⟩ := writeBuf_ok_props hBack hGetA hAlA hcCont hw
          refine ⟨(writeBuf_allocs_length hw).trans hLenS0, Heap.sameOutside_trans hFrameS0 hSOw, hDoneMem,
            a.write (dstBuf.toAllocCoord c) v, hGetA', hDimsA, hEsA, hStA, hAlA, fun key hKey => by
              rw [hCellsNe key (hDimsA ▸ Ne.symm (hKey c (List.mem_append_right _ List.mem_cons_self)))]
              exact hUntouched key fun c' hc' => hKey c' (List.mem_append_left _ hc'),
            fun c' hc' => (List.mem_append.mp hc').elim (fun hd => by
              obtain ⟨cSrc', hEv', hRes'⟩ := hDoneOk c' hd
              have hc'Cont := (containsCoord_iff_domain hNb c').mpr ((Box.mem_allCoords_iff _ _).mp (hDoneInAll c' hd)).2
              have hReadPres : h'.readBuf dstBuf c' = s0.heap.readBuf dstBuf c' := by
                rw [readBuf_of_alloc hc'Cont hBack hGetA' hAlA, readBuf_of_alloc hc'Cont hBack hGetA hAlA]
                simp [Alloc.write, hDimsA ▸ hDistinctKey (hDoneInAll c' hd) hcInAll (fun h => hcNotDone (h ▸ hd))]
              exact ⟨cSrc', hEv', by unfold CopyCellPost at hRes' ⊢; rwa [hReadPres]⟩)
            (fun hs => by simp only [List.mem_singleton] at hs; subst c'; exact ⟨cSrc, hEv, hPostC hReadC⟩)⟩
        have hStepP : P (done ++ [c]) sNext := by
          rcases hBr with ⟨hInS, v, h', hr, hw, rfl⟩ | ⟨hInS, ⟨hpad, rfl⟩ | ⟨padBuf, v, h', hpad, hInP, hr, hw, rfl⟩⟩
          · have hRd0 : st.heap.readBuf srcBuf cSrc = some v := by
              rcases hSrcOk with hDisjS | ⟨hSrcBk, hFoldEq⟩
              · rwa [← readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 hDisjS cSrc]
              · have hSrcCont := (containsCoord_iff _ _).mp (Bool.and_eq_true _ _ |>.mp hInS).2
                have hFEq := hFoldEq c cSrc hcCont (by rwa [canonCoord_of_length
                  (by simpa [BufferVal.domain, BufferVal.rank] using ((Box.mem_allCoords_iff _ _).mp hcInAll).1)]) hSrcCont
                rw [readBuf_of_alloc hSrcCont hSrcBk hGetA hAlA] at hr
                rw [readBuf_of_alloc hSrcCont hSrcBk hGet0 hAlive0]; simpa [hDimsA, hFEq, hCellSame] using hr
            exact hLiftWrite hw fun hReadC => by unfold CopyCellPost; simp [hInS, hRd0, hReadC]
          · refine ⟨hLenS0, hFrameS0, hDoneMem, a, hGetA, hDimsA, hEsA, hStA, hAlA,
              fun key hKey => hUntouched key fun c' hc' => hKey c' (List.mem_append_left _ hc'),
              fun c' hc' => (List.mem_append.mp hc').elim (hDoneOk c') fun hs => by
                simp only [List.mem_singleton] at hs; subst c'; refine ⟨cSrc, hEv, ?_⟩
                unfold CopyCellPost; simp only [hInS, Bool.false_eq_true, ↓reduceIte, hpad]
                rw [readBuf_of_alloc hcCont hBack hGetA hAlA, readBuf_of_alloc hcCont hBack hGet0 hAlive0, hDimsA, hCellSame]⟩
          · exact hLiftWrite hw fun hReadC => by
              unfold CopyCellPost; simp [hInS, hpad, hInP, hReadC, ← readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 (hDisjP padBuf hpad) c, hr]
        rw [show done ++ c :: rest = (done ++ [c]) ++ rest by simp]
        exact ih (done ++ [c]) sNext s1 hNdRest (fun x hx => hSub x (List.mem_cons_of_mem _ hx))
          (fun x hx hmem => (List.mem_append.mp hmem).elim (hDisj x (List.mem_cons_of_mem _ hx))
            (fun h2 => by simp at h2; subst h2; exact hcNotRest hx)) hStepP h0
    obtain ⟨_, _, _, a₁, hGet1, hDims1, hEs1, hSt1, hAl1, hUntouched1, hAllOk⟩ := by
      simpa using hFoldInv (Box.allCoords dstBuf.domain) [] st st' (box_allCoords_nodup _) (fun _ h => h) (by simp)
        ⟨rfl, Heap.sameOutside_refl _ _, by simp, a₀, hGet0, rfl, rfl, rfl, hAlive0, fun _ _ => rfl, by simp⟩ hExec
    refine ⟨a₁, hGet1, hDims1, hEs1, hSt1, hAl1.trans hAlive0.symm,
      fun key hNotWr => hUntouched1 key fun c' hc' hfold => hNotWr
        ⟨dstBuf, List.mem_cons_self, hBack, hNotEmp, c',
          (containsCoord_iff_domain hNb c').mpr ((Box.mem_allCoords_iff _ _).mp hc').2, hfold⟩,
      fun c hc => by
        let cCanon := canonCoord dstBuf.rank c
        have hAgree : ∀ d < dstBuf.rank, cCanon.getD d 0 = c.getD d 0 := fun d hd => canonCoord_getD hd c
        obtain ⟨cSrc, hEv, hRes⟩ := hAllOk cCanon <| (Box.mem_allCoords_iff _ _).mpr
          ⟨by simp [cCanon, canonCoord_length, BufferVal.domain, BufferVal.rank],
           (containsCoord_iff_domain hNb cCanon).mp ((ContainsCoord_congr dstBuf hAgree).mpr hc)⟩
        exact ⟨cSrc, hEv, by unfold CopyCellPost at hRes ⊢; rwa [readBuf_congr st'.heap hCM (fun d hd => (hAgree d hd).symm),
          readBuf_congr st.heap hCM (fun d hd => (hAgree d hd).symm)]⟩⟩

theorem execCopyStmt_sound {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hExec : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st'.sems = st.sems ∧ st'.trace = st.trace ∧ st'.nextTraceToken = st.nextTraceToken ∧
    st'.heap.allocs.length = st.heap.allocs.length ∧
    Heap.SameOutside (dstBuf.allocId?.toList) st.heap st'.heap ∧
    (∀ (dstId : AllocId) (a₀ : Alloc),
      dstBuf.backing = .alloc dstId →
      st.heap.get? dstId = some a₀ →
      a₀.alive = true →
      NonBroadcast dstBuf →
      CoordMapInRange dstBuf →
      InjectiveStorage dstBuf a₀.dims →
      srcBuf.backing ≠ .alloc dstId →
      (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) →
      ∃ a₁ : Alloc,
        st'.heap.get? dstId = some a₁ ∧
        a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧
        a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
        (∀ key : Coord, ¬ CellInWrittenRegion [dstBuf] dstId a₀.dims key →
          a₁.cells key = a₀.cells key) ∧
        ∀ c : Coord, dstBuf.ContainsCoord c →
          let cCanon := canonCoord dstBuf.rank c
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX cCanon)) = .ok cSrc ∧
            CopyCellPost st st' srcBuf dstBuf padBuf? c cCanon cSrc) := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := execCopyStmt_aliased_sound hPureX hExec
  exact ⟨h1, h2, h3, h4, h5, fun dstId a₀ hB hG hAl hNb hCM hInj hDisjS hDisjP =>
    h6 dstId a₀ hB hG hAl hNb hCM hInj (Or.inl hDisjS) hDisjP⟩

/-- Precondition for a single destination coordinate `c` in `execCopyStmt_complete`. -/
def CopyCellPre (st : RuntimeState) (srcBuf : BufferVal)
    (padBuf? : Option BufferVal) (c cSrc : Coord) : Prop :=
  if !srcBuf.isNull && srcBuf.containsCoord cSrc then
    (st.heap.readBuf srcBuf cSrc).isSome = true
  else
    match padBuf? with
    | some padBuf =>
      (!padBuf.isNull && padBuf.containsCoord c) = true ∧
      (st.heap.readBuf padBuf c).isSome = true
    | none => True

/-- **Aliased-safe Completeness of `execCopyStmt`**: allows `srcBuf.backing = .alloc dstId`
    unconditionally (since `dstId` remains live throughout the copy loop). -/
theorem execCopyStmt_aliased_complete {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hReady : (dstBuf.isEmpty || dstBuf.isNull) = true ∨
      ∃ (dstId : AllocId) (a₀ : Alloc),
        dstBuf.backing = .alloc dstId ∧
        st.heap.get? dstId = some a₀ ∧
        a₀.alive = true ∧
        NonBroadcast dstBuf ∧
        (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) ∧
        ∀ c ∈ Box.allCoords dstBuf.domain,
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c)) = .ok cSrc ∧
            CopyCellPre st srcBuf padBuf? c cSrc) :
    ∃ st', execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st' := by
  unfold execCopyStmt
  by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
  · exact ⟨st, by simp [hSkip, pure, Except.pure]⟩
  · obtain ⟨dstId, a₀, hBack, hGet0, hAl0, hNb, hDisjP, hAll⟩ := hReady.resolve_left hSkip
    simp only [hSkip, Bool.false_eq_true, ↓reduceIte]
    let Inv (s0 : RuntimeState) : Prop :=
      s0.heap.allocs.length = st.heap.allocs.length ∧ Heap.SameOutside [dstId] st.heap s0.heap ∧
      ∃ a : Alloc, s0.heap.get? dstId = some a ∧ a.alive = true ∧ a.dims = a₀.dims ∧
        ∀ key, (a₀.cells key).isSome = true → (a.cells key).isSome = true
    suffices ∀ (rem : List Coord) (s0 : RuntimeState), (∀ c ∈ rem, c ∈ Box.allCoords dstBuf.domain) → Inv s0 →
        ∃ s1, rem.foldlM (copyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?) s0 = .ok s1 from
      this (Box.allCoords dstBuf.domain) st (fun _ h => h) ⟨rfl, Heap.sameOutside_refl _ _, a₀, hGet0, hAl0, rfl, fun _ h => h⟩
    intro rem; induction rem with
    | nil => intro s0 _ _; exact ⟨s0, rfl⟩
    | cons c rest ih =>
      intro s0 hSub ⟨hLenS0, hFrameS0, a, hGetA, hAlA, hDimsA, hMonoA⟩
      have hcInAll := hSub c List.mem_cons_self
      have hcCont := (containsCoord_iff_domain hNb c).mpr ((Box.mem_allCoords_iff _ _).mp hcInAll).2
      obtain ⟨cSrc, hEv, hBranch⟩ := hAll c hcInAll
      have hEvR := (evalIntExprList_of_pure_ok_iff (td := td) (st := s0) hPureX).mpr ⟨hEv, rfl⟩
      have hWriteInv : ∀ v : Val, ∃ h', s0.heap.writeBuf dstBuf c v = some h' ∧ Inv { s0 with heap := h' } := fun v => by
        obtain ⟨h', hw⟩ := writeBuf_exists hBack hGetA hAlA hcCont (v := v)
        obtain ⟨hSOw, hGetA', _, _⟩ := writeBuf_ok_props hBack hGetA hAlA hcCont hw
        exact ⟨h', hw, (writeBuf_allocs_length hw).trans hLenS0, Heap.sameOutside_trans hFrameS0 hSOw,
          a.write (dstBuf.toAllocCoord c) v, hGetA', hAlA, hDimsA,
          fun key hk => by simp only [Alloc.write]; split <;> [rfl; exact hMonoA key hk]⟩
      suffices ∃ sNext, copyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? s0 c = .ok sNext ∧ Inv sNext by
        obtain ⟨sNext, hStepOk, hInvN⟩ := this
        rw [List.foldlM_cons]; simp only [bind, Except.bind, hStepOk]
        exact ih sNext (fun x hx => hSub x (List.mem_cons_of_mem _ hx)) hInvN
      unfold copyStep; simp only [bind, Except.bind, hEvR]; unfold CopyCellPre at hBranch
      by_cases hInS : (!srcBuf.isNull && srcBuf.containsCoord cSrc) = true
      · simp only [hInS, ↓reduceIte] at hBranch ⊢
        obtain ⟨v, hvCur⟩ : ∃ v, s0.heap.readBuf srcBuf cSrc = some v := by
          by_cases hSame : srcBuf.backing = .alloc dstId
          · have hSrcCont := (containsCoord_iff _ _).mp (Bool.and_eq_true _ _ |>.mp hInS).2
            rw [readBuf_of_alloc hSrcCont hSame hGet0 hAl0] at hBranch
            rw [readBuf_of_alloc hSrcCont hSame hGetA hAlA, hDimsA]; exact Option.isSome_iff_exists.mp (hMonoA _ hBranch)
          · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hBranch
            exact ⟨v, by rwa [readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 hSame cSrc]⟩
        obtain ⟨h', hw, hInv'⟩ := hWriteInv v; exact ⟨{ s0 with heap := h' }, by simp [hvCur, hw], hInv'⟩
      · simp only [hInS, Bool.false_eq_true, ↓reduceIte] at hBranch ⊢
        cases hpad : padBuf? with
        | none => exact ⟨s0, rfl, hLenS0, hFrameS0, a, hGetA, hAlA, hDimsA, hMonoA⟩
        | some padBuf =>
          simp only [hpad] at hBranch; obtain ⟨hInP, hRdP⟩ := hBranch; obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hRdP
          obtain ⟨h', hw, hInv'⟩ := hWriteInv v
          exact ⟨{ s0 with heap := h' }, by simp [hInP, readBuf_eq_of_sameOutside_len hFrameS0 hLenS0 (hDisjP padBuf hpad) c, hv, hw], hInv'⟩

/-- **Progress / Completeness of `execCopyStmt`**:
    whenever `dstBuf` is either empty/null OR live mutable non-broadcast with disjoint `srcBuf`/`padBuf?`,
    and every coordinate in `Box.allCoords dstBuf.domain` evaluates `srcX` cleanly and has readable
    `srcBuf` (or `padBuf` when out of `srcBuf`), `execCopyStmt` succeeds! -/
theorem execCopyStmt_complete {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPureX : isPureExprList srcX = true)
    (hReady : (dstBuf.isEmpty || dstBuf.isNull) = true ∨
      ∃ (dstId : AllocId) (a₀ : Alloc),
        dstBuf.backing = .alloc dstId ∧
        st.heap.get? dstId = some a₀ ∧
        a₀.alive = true ∧
        NonBroadcast dstBuf ∧
        srcBuf.backing ≠ .alloc dstId ∧
        (∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId) ∧
        ∀ c ∈ Box.allCoords dstBuf.domain,
          ∃ cSrc : Coord,
            srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c)) = .ok cSrc ∧
            CopyCellPre st srcBuf padBuf? c cSrc) :
    ∃ st', execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st' :=
  execCopyStmt_aliased_complete hPureX (hReady.elim Or.inl fun ⟨dstId, a₀, h1, h2, h3, h4, _, h6, h7⟩ =>
    Or.inr ⟨dstId, a₀, h1, h2, h3, h4, h6, h7⟩)

/-! ### `bindOutputCoords`, `unslicedDim`, and Copy-Edge Semantic Helpers -/

private theorem bindOutputCoords_foldl_not_mem (c : Coord) {v : Var} :
    ∀ (off : Nat) (ds : List Var) (e : Env), v ∉ ds →
      (ds.zipIdx off).foldl (fun e' (w, i) => e'.set w (.int (c.getD i 0))) e v = e v
  | _, [], _, _ => rfl
  | off, w :: rest, e, hnot => by
    simp only [List.zipIdx_cons, List.foldl_cons]
    rw [bindOutputCoords_foldl_not_mem c (off + 1) rest _ (fun h => hnot (List.mem_cons_of_mem _ h)),
      Env.set_ne e _ (fun (h : v = w) => hnot (h ▸ List.mem_cons_self))]

theorem bindOutputCoords_not_mem (env : Env) (dims : List Var) (c : Coord)
    {v : Var} (hNot : v ∉ dims) :
    bindOutputCoords env dims c v = env v :=
  bindOutputCoords_foldl_not_mem c 0 dims env hNot

theorem bindOutputCoords_getElem (env : Env) {dims : List Var} (hnd : dims.Nodup) (c : Coord)
    {k : Nat} {v : Var} (hk : dims[k]? = some v) :
    bindOutputCoords env dims c v = some (.int (c.getD k 0)) := by
  unfold bindOutputCoords
  suffices ∀ (off : Nat) (ds : List Var) (e : Env), ds.Nodup → ∀ j, ds[j]? = some v →
      (ds.zipIdx off).foldl (fun e' (w, i) => e'.set w (.int (c.getD i 0))) e v =
        some (.int (c.getD (off + j) 0)) by simpa using this 0 dims env hnd k hk
  intro off ds; induction ds generalizing off with
  | nil => intro _ _ _ hj; simp at hj
  | cons w rest ih =>
    intro e hnd' j hj; obtain ⟨hwNot, hndR⟩ := List.nodup_cons.mp hnd'
    simp only [List.zipIdx_cons, List.foldl_cons]
    cases j with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hj; subst hj; rw [bindOutputCoords_foldl_not_mem c (off + 1) rest _ hwNot]; simp [Env.set]
    | succ j' => simpa [Nat.add_assoc, Nat.add_comm 1 j'] using ih (off + 1) _ hndR j' hj

theorem dropSlicedCoords_of_all_none {slices : List (Option Expr)}
    (hAll : slices.all Option.isNone = true) (c : Coord) :
    dropSlicedCoords slices c = c := by
  suffices ∀ (k : Nat) (xs : Coord),
      (xs.zipIdx k).filterMap (fun (x, d) => match slices[d]? with | some (some _) => none | _ => some x) = xs from this 0 c
  intro k xs; induction xs generalizing k with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.zipIdx_cons, List.filterMap_cons]
    have hnone : (match slices[k]? with | some (some _) => (none : Option Int) | _ => some x) = some x := by
      cases hk : slices[k]? with | none => rfl | some s? =>
      have := List.all_eq_true.mp hAll s? (List.mem_of_getElem? hk); cases s? <;> simp_all
    rw [hnone]; simpa using ih (k + 1)

/-- `unslicedDim` arithmetic: if `∀ d < k, unslicedDim slices d < rank` and `slices.length ≤ rank`,
    then `k ≤ rank - (slices.filter Option.isSome).length`. -/
theorem unslicedDim_bound_rank {slices : List (Option Expr)} {rank k : Nat}
    (hSLen : slices.length ≤ rank)
    (hUns : ∀ d < k, unslicedDim slices d < rank) :
    k ≤ rank - (slices.filter Option.isSome).length := by
  let step : Nat → Option Expr × Nat → Nat := fun od p => if p.2 ≤ od && p.1.isSome then od + 1 else od
  have hBound : ∀ (xs : List (Option Expr)) (off od : Nat),
      od + 1 + (xs.filter Option.isSome).length ≤ max ((xs.zipIdx off).foldl step od + 1) (off + xs.length) := by
    intro xs; induction xs with
    | nil => intro off od; simp
    | cons s? rest ih =>
      intro off od; simp only [List.zipIdx_cons, List.foldl_cons, List.length_cons]
      have hIH := ih (off + 1) (step od (s?, off)); have hLenF := List.length_filter_le (l := rest) Option.isSome
      cases s? with
      | none => rw [show step od (none, off) = od by simp [step]] at hIH ⊢; simp only [List.filter_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]; omega
      | some e =>
        simp only [List.filter_cons, Option.isSome_some, ↓reduceIte, List.length_cons]
        by_cases hle : off ≤ od
        · rw [show step od (some e, off) = od + 1 by simp [step, hle]] at hIH ⊢; omega
        · omega
  cases k with
  | zero => omega
  | succ k' =>
    have hD := hUns k' (by omega); have hB := hBound slices 0 k'
    change k' + 1 + (slices.filter Option.isSome).length ≤ max (unslicedDim slices k' + 1) (0 + slices.length) at hB; omega

private theorem mem_zipIdx_iff {α : Type _} {l : List α} {x : α} {i : Nat} :
    (x, i) ∈ l.zipIdx ↔ l[i]? = some x :=
  ⟨fun h => by have ⟨_, hlt, heq⟩ := List.mem_zipIdx h; simp only [Nat.sub_zero] at heq; rw [List.getElem?_eq_getElem (by omega), ← heq],
   fun h => by have ⟨hlt, heq⟩ := List.getElem?_eq_some_iff.mp h; rw [List.mem_iff_getElem]; exact ⟨i, by simp [hlt], by simp [heq]⟩⟩

private theorem zipIdx_filter_eq_singleton {α : Type _} {xs : List α} {p : α → Bool} {a₀ : α} {d₀ : Nat}
    (h : (xs.zipIdx).filter (fun x => p x.1) = [(a₀, d₀)]) :
    xs[d₀]? = some a₀ ∧ p a₀ = true ∧ ∀ k a, xs[k]? = some a → k ≠ d₀ → p a = false := by
  have hm := List.mem_filter.mp (h ▸ List.mem_cons_self)
  refine ⟨mem_zipIdx_iff.mp hm.1, hm.2, fun k a hk hne => ?_⟩
  cases hp : p a
  · rfl
  · have hIn := (List.mem_filter (p := fun x : α × Nat => p x.1)).mpr ⟨mem_zipIdx_iff.mpr hk, hp⟩
    rw [h, List.mem_singleton, Prod.mk.injEq] at hIn; exact absurd hIn.2 hne

/-- Unpack `extractSingleSlice rank slices = some (d, e)`. -/
theorem extractSingleSlice_spec {rank : Nat} {slices : List (Option Expr)} {d : Nat} {e : Expr}
    (h : extractSingleSlice rank slices = some (d, e)) :
    d < rank ∧ slices[d]? = some (some e) ∧
    ∀ (k : Nat) (s? : Option Expr), slices[k]? = some s? → k ≠ d → s? = none := by
  unfold extractSingleSlice at h; dsimp only at h
  split at h <;> [skip; simp at h]; rename_i d' e' hF
  split at h <;> [skip; simp at h]; rename_i hlt; cases h
  obtain ⟨⟨s?, idx⟩, hZ, hMap⟩ := List.mem_filterMap.mp (hF ▸ List.mem_cons_self)
  cases s? with | none => simp at hMap | some e0 =>
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hMap; rcases hMap with ⟨rfl, rfl⟩
  refine ⟨hlt, mem_zipIdx_iff.mp hZ, fun k sk hk hne => ?_⟩
  cases sk with | none => rfl | some ek =>
  have hIn : (k, ek) ∈ (slices.zipIdx).filterMap (fun (s?, d) => s?.map (d, ·)) :=
    List.mem_filterMap.mpr ⟨(some ek, k), mem_zipIdx_iff.mpr hk, rfl⟩
  rw [hF, List.mem_singleton, Prod.mk.injEq] at hIn; exact absurd hIn.1 hne

/-- Unpack `extractSingleCrop rank crop = some (d, lo, hi)`. -/
theorem extractSingleCrop_spec {rank : Nat} {crop : BoxExpr} {d : Nat} {lo hi : Expr}
    (h : extractSingleCrop rank crop = some (d, lo, hi)) :
    d < rank ∧ crop[d]? = some ⟨some lo, some hi⟩ ∧
    ∀ (k : Nat) (iv : IntervalExpr), crop[k]? = some iv → k ≠ d → isUnconstrainedInterval iv = true := by
  unfold extractSingleCrop at h; dsimp only at h
  split at h <;> [skip; simp at h]; rename_i iv0 d0 hF
  split at h <;> [skip; simp at h]; rename_i hlt
  cases hm : iv0.min with | none => simp [hm] at h | some lo0 =>
  cases hM : iv0.max with | none => simp [hm, hM] at h | some hi0 =>
  simp only [hm, hM, Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl, rfl⟩
  obtain ⟨hAt, _, hOther⟩ := zipIdx_filter_eq_singleton (p := fun iv => !isUnconstrainedInterval iv) hF
  exact ⟨hlt, (by cases iv0; simp_all : iv0 = ⟨some lo0, some hi0⟩) ▸ hAt, fun k iv hk hne => by simpa using hOther k iv hk hne⟩

private theorem evalPureBox_exists_contains {fnEnv : PureExprEnv} {ρ : Env} {box : BoxExpr} {x : Coord}
    (h : ∀ k iv, box[k]? = some iv →
      ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi ∧ OptIntervalContains oi (x.getD k 0)) :
    ∃ eBox, evalPureBox fnEnv ρ box = .ok eBox ∧ MathBuf.CoordInOptBox eBox x := by
  induction box generalizing x with
  | nil => exact ⟨[], rfl, fun _ _ _ h => by simp at h⟩
  | cons iv rest ih =>
    have hTail : ∀ j, x.tail.getD j 0 = x.getD (j + 1) 0 := fun j => by cases x <;> rfl
    obtain ⟨oi0, he0, hc0⟩ := h 0 iv rfl
    obtain ⟨erest, heR, hcR⟩ := ih (x := x.tail) fun j iv' hj => by simpa [hTail j] using h (j + 1) iv' hj
    refine ⟨oi0 :: erest, by unfold evalPureBox at heR ⊢; simp [List.mapM_cons, he0, heR, bind, Except.bind, pure, Except.pure], ?_⟩
    rintro (_ | j) lo? hi? hj
    · simp only [List.getElem?_cons_zero, Option.some.injEq] at hj; subst hj; exact hc0
    · simpa [hTail j] using hcR j lo? hi? hj

/-- Semantic soundness of `edgeInputCropImplied`:
    whenever `edgeInputCropImplied o dstRank inp = true`, `inp.outputCrop` is pure,
    `c` satisfies `inp.outputCrop`, and `inp.bounds` evaluates to `cSrc` at `c`,
    then `inp.inputCrop` evaluates and contains `cSrc`. -/
theorem edgeInputCropImplied_sound {fnEnv : PureExprEnv} {ρ : Env}
    {o : FuncOutput} {dstRank : Nat} {inp : FuncInput}
    (hImp : edgeInputCropImplied o dstRank inp = true)
    (hDimsNd : o.dims.Nodup)
    (hPureOutCrop : ∀ iv ∈ inp.outputCrop,
      (∀ e, iv.min = some e → isPureExpr e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true))
    {outCropBox : List (Option Int × Option Int)} {c cSrc : Coord}
    (hOutCrop : evalPureBox fnEnv ρ inp.outputCrop = .ok outCropBox)
    (hInOut : MathBuf.CoordInOptBox outCropBox c)
    (hSrcEv : (inp.bounds.mapM fun iv =>
      match iv.min with
      | some e => (evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) e).toOption
      | none => none) = some cSrc) :
    ∃ inCropBox : List (Option Int × Option Int),
      evalPureBox fnEnv ρ inp.inputCrop = .ok inCropBox ∧
      MathBuf.CoordInOptBox inCropBox cSrc := by
  have hUnconEval : ∀ {iv : IntervalExpr} {x : Int}, isUnconstrainedInterval iv = true →
      ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi ∧ OptIntervalContains oi x := fun {iv} _ hu => by
    rcases iv with ⟨_ | _, _ | _⟩ <;> simp [isUnconstrainedInterval] at hu
    exact ⟨(none, none), rfl, by simp [OptIntervalContains]⟩
  unfold edgeInputCropImplied at hImp
  by_cases hAllIC : inp.inputCrop.all isUnconstrainedInterval = true
  · exact evalPureBox_exists_contains fun _ iv hk => hUnconEval (List.all_eq_true.mp hAllIC iv (List.mem_of_getElem? hk))
  · simp only [hAllIC, Bool.false_eq_true, ↓reduceIte] at hImp
    cases hExt : extractSingleCrop dstRank inp.outputCrop with | none => simp [hExt] at hImp | some trip =>
    rcases trip with ⟨d, lo, hi⟩; simp only [hExt] at hImp
    cases hVd : o.dims[d]? with | none => simp [hVd] at hImp | some vd =>
    simp only [hVd, Bool.and_eq_true] at hImp; rcases hImp with ⟨hSliceNone, hConcat⟩
    have hOutD : inp.outputCrop[d]? = some ⟨some lo, some hi⟩ := (extractSingleCrop_spec hExt).2.1
    unfold concatInputCropImplied at hConcat; simp only [hAllIC, Bool.false_eq_true, ↓reduceIte] at hConcat
    split at hConcat <;> [skip; simp at hConcat]; rename_i icIv dIn bIv hInF hBIv
    by_cases hNeD : (dIn != d) = true
    · simp [hNeD] at hConcat
    · simp only [hNeD, Bool.false_eq_true, ↓reduceIte, Bool.or_eq_true] at hConcat
      have hdEq : dIn = d := by simpa [bne_iff_ne] using hNeD
      subst hdEq
      have hPureLo : isPureExpr lo = true := (hPureOutCrop _ (List.mem_of_getElem? hOutD)).1 lo rfl
      obtain ⟨hOutLen, hOutGet⟩ := evalPureBox_eq_ok_iff.mp hOutCrop
      have hdOut : dIn < outCropBox.length := hOutLen.symm ▸ (List.getElem?_eq_some_iff.mp hOutD).1
      rcases hPair : outCropBox[dIn] with ⟨loOut?, hiOut?⟩
      have hOiOut : outCropBox[dIn]? = some (loOut?, hiOut?) := hPair ▸ List.getElem?_eq_getElem hdOut
      obtain ⟨hEvLo', hEvHi'⟩ := (evalPureInterval_iff fnEnv ρ _ loOut? hiOut?).mp (hOutGet dIn _ _ hOutD hOiOut)
      cases loOut? with | none => simp [OptEndpointEval] at hEvLo' | some vLo =>
      cases hiOut? with | none => simp [OptEndpointEval] at hEvHi' | some vHi =>
      obtain ⟨hCLo, hCHi⟩ := hInOut dIn (some vLo) (some vHi) hOiOut
      have hCLo' := hCLo vLo rfl; have hCHi' : c.getD dIn 0 ≤ vHi := hCHi vHi rfl
      obtain ⟨hSrcLen, hSrcGet⟩ := list_mapM_option_eq_some_iff.mp hSrcEv
      have hdSrc : dIn < cSrc.length := hSrcLen.symm ▸ (List.getElem?_eq_some_iff.mp hBIv).1
      have hCSrcD : cSrc[dIn]? = some cSrc[dIn] := List.getElem?_eq_getElem hdSrc
      have hEvSrcD := hSrcGet dIn bIv cSrc[dIn] hBIv hCSrcD
      obtain ⟨hInCropD, _, hOtherUncon⟩ := zipIdx_filter_eq_singleton (p := fun iv => !isUnconstrainedInterval iv) hInF
      have hVarVal : evalPureInt fnEnv (bindOutputCoords ρ o.dims c) (.var vd) = .ok (c.getD dIn 0) := by
        simp [evalPureInt_eq_ok_iff, evalPureExpr, evalExpr, Except.map, bindOutputCoords_getElem ρ hDimsNd c hVd]
      rcases hConcat with hSym | hCF
      · cases hi with
        | binOp op hiEnd rhs =>
          cases op <;> try simp at hSym
          cases rhs <;> try simp at hSym
          rename_i k; by_cases hk1 : k = 1
          · subst hk1
            simp_bool at hSym; rcases hSym with ⟨⟨⟨⟨hLoNoDims, hIcMin⟩, hIcMax⟩, hBMin⟩, _⟩
            obtain ⟨vHiEnd, v1, hHiEnd, hV1, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) (by rfl) hEvHi'
            rw [evalPureInt_const, Except.ok.injEq] at hV1; subst hV1
            rw [optExprBeq_eq_true_imp hBMin, dropSlicedCoords_of_all_none hSliceNone] at hEvSrcD
            have hSubVal : evalPureInt fnEnv (bindOutputCoords ρ o.dims c) (.binOp .sub (.var vd) lo) = .ok (c.getD dIn 0 - vLo) :=
              evalPureInt_binOp (op := .sub) hPureLo hVarVal
                (by rw [evalPureInt_eq_ok_iff, evalPureExpr_agreeOn fnEnv lo fun w hw =>
                      bindOutputCoords_not_mem ρ o.dims c fun hm => by have := List.all_eq_true.mp hLoNoDims w hm; simp [hw] at this]
                    exact evalPureInt_eq_ok_iff.mp hEvLo')
            simp only [hSubVal, Except.toOption, Option.some.injEq] at hEvSrcD
            have hCSrcGetD : cSrc.getD dIn 0 = c.getD dIn 0 - vLo := by simp [List.getD_eq_getElem?_getD, hCSrcD, ← hEvSrcD]
            have hEvIcD : evalPureInterval fnEnv ρ icIv = .ok (some 0, some ((vHiEnd - vLo) - 1)) := by
              rw [evalPureInterval_iff, optExprBeq_eq_true_imp hIcMin, optExprBeq_eq_true_imp hIcMax]
              exact ⟨evalPureInt_const fnEnv ρ 0,
                evalPureInt_binOp (by rfl) (evalPureInt_binOp hPureLo hHiEnd hEvLo') (evalPureInt_const fnEnv ρ 1)⟩
            refine evalPureBox_exists_contains fun k iv hk => ?_
            by_cases hkd : k = dIn
            · subst hkd; rw [hInCropD, Option.some.injEq] at hk; subst hk
              have hCHi'' : c.getD k 0 ≤ vHiEnd - 1 := hCHi'
              exact ⟨(some 0, some ((vHiEnd - vLo) - 1)), hEvIcD, ⟨fun _ h => by cases h; omega, fun _ h => by cases h; omega⟩⟩
            · exact hUnconEval (by simpa using hOtherUncon k iv hk hkd)
          · simp [hk1] at hSym
        | _ => simp at hSym
      · cases lo <;> simp at hCF
        cases hi <;> simp at hCF
        rename_i a b
        simp only [OptEndpointEval, evalPureInt_const, Except.ok.injEq] at hEvLo' hEvHi'
        subst hEvLo'; subst hEvHi'
        rcases hCF with ⟨⟨hIcMin, hIcMax⟩, hBMatch⟩
        have hCSrcGetD : cSrc.getD dIn 0 = c.getD dIn 0 - a := by
          rw [dropSlicedCoords_of_all_none hSliceNone] at hEvSrcD
          rcases hBMatch with ⟨hBMin, _⟩ | ⟨hBMin, _⟩
          · rw [optExprBeq_eq_true_imp hBMin] at hEvSrcD
            by_cases ha0 : a = 0
            · subst ha0; simp only [↓reduceIte, hVarVal, Except.toOption, Option.some.injEq] at hEvSrcD
              simp [List.getD_eq_getElem?_getD, hCSrcD, ← hEvSrcD]
            · simp only [ha0, ↓reduceIte] at hEvSrcD
              have hAddVal : evalPureInt fnEnv (bindOutputCoords ρ o.dims c) (.binOp .add (.var vd) (.const (-a))) =
                  .ok (c.getD dIn 0 + (-a)) :=
                evalPureInt_binOp (op := .add) (by rfl) hVarVal (evalPureInt_const _ _ (-a))
              simp only [hAddVal, Except.toOption, Option.some.injEq] at hEvSrcD
              simp [List.getD_eq_getElem?_getD, hCSrcD, ← hEvSrcD]; omega
          · rw [optExprBeq_eq_true_imp hBMin] at hEvSrcD
            have hSubVal : evalPureInt fnEnv (bindOutputCoords ρ o.dims c) (.binOp .sub (.var vd) (.const a)) =
                .ok (c.getD dIn 0 - a) :=
              evalPureInt_binOp (op := .sub) (by rfl) hVarVal (evalPureInt_const _ _ a)
            simp only [hSubVal, Except.toOption, Option.some.injEq] at hEvSrcD
            simp [List.getD_eq_getElem?_getD, hCSrcD, ← hEvSrcD]
        have hEvIcD : evalPureInterval fnEnv ρ icIv = .ok (some 0, some (b - a)) := by
          rw [evalPureInterval_iff, optExprBeq_eq_true_imp hIcMin, optExprBeq_eq_true_imp hIcMax]
          exact ⟨evalPureInt_const fnEnv ρ 0, evalPureInt_const fnEnv ρ (b - a)⟩
        refine evalPureBox_exists_contains fun k iv hk => ?_
        by_cases hkd : k = dIn
        · subst hkd; rw [hInCropD, Option.some.injEq] at hk; subst hk
          exact ⟨(some 0, some (b - a)), hEvIcD, ⟨fun _ h => by cases h; omega, fun _ h => by cases h; omega⟩⟩
        · exact hUnconEval (by simpa using hOtherUncon k iv hk hkd)

/-- Specification predicate for `classifyExtOutputCopy`. -/
def ClassifyExtCopyProp (o : FuncOutput) (rank : Nat) (inputs : List FuncInput) :
    ExtCopyCoverKind → Prop
  | .direct =>
    ∃ inp, inputs = [inp] ∧
      inp.outputCrop.all isUnconstrainedInterval = true ∧
      inp.outputSlice.all Option.isNone = true ∧
      inp.inputCrop.all isUnconstrainedInterval = true
  | .stackDim d sliceExprs =>
    d < rank ∧ inputs.length = sliceExprs.length ∧
    ∀ (i : Nat) (inp : FuncInput) (e : Expr), inputs[i]? = some inp → sliceExprs[i]? = some e →
      inp.outputCrop.all isUnconstrainedInterval = true ∧
      inp.inputCrop.all isUnconstrainedInterval = true ∧
      extractSingleSlice rank inp.outputSlice = some (d, e)
  | .concatDim d ranges =>
    d < rank ∧ inputs.length = ranges.length ∧
    ∃ vd, o.dims[d]? = some vd ∧
    ∀ (i : Nat) (inp : FuncInput) (r : Expr × Expr), inputs[i]? = some inp → ranges[i]? = some r →
      inp.outputSlice.all Option.isNone = true ∧
      extractSingleCrop rank inp.outputCrop = some (d, r.1, r.2) ∧
      concatInputCropImplied o.dims vd d r.1 r.2 inp = true

/-- Unpack `classifyExtOutputCopy o rank inputs = some cov`. -/
theorem classifyExtOutputCopy_spec {o : FuncOutput} {rank : Nat} {inputs : List FuncInput}
    {cov : ExtCopyCoverKind} (h : classifyExtOutputCopy o rank inputs = some cov) :
    ClassifyExtCopyProp o rank inputs cov := by
  unfold classifyExtOutputCopy at h
  cases inputs with
  | nil => simp at h
  | cons inp0 rest =>
    cases rest with
    | nil =>
      dsimp only at h; split at h
      · rename_i hDir; cases h; simp_bool at hDir; exact ⟨inp0, rfl, hDir.1.1, hDir.1.2, hDir.2⟩
      · cases hS : extractSingleSlice rank inp0.outputSlice with
        | some p =>
          rcases p with ⟨d, e⟩; simp only [hS] at h; split at h <;> [skip; simp at h]
          rename_i hOk; cases h; simp_bool at hOk
          exact ⟨(extractSingleSlice_spec hS).1, rfl, fun i inp e' hi he => by cases i <;> simp_all⟩
        | none =>
          simp only [hS] at h
          cases hC : extractSingleCrop rank inp0.outputCrop with | none => simp [hC] at h | some trip =>
          rcases trip with ⟨d, lo, hi⟩; simp only [hC] at h
          cases hVd : o.dims[d]? with | none => simp [hVd] at h | some vd =>
          simp only [hVd] at h; split at h <;> [skip; simp at h]
          rename_i hOk; cases h; simp_bool at hOk
          exact ⟨(extractSingleCrop_spec hC).1, rfl, vd, hVd, fun i inp r hi' hr => by
            cases i with | zero => simp at hi' hr; subst hi' hr; exact ⟨hOk.1, hC, hOk.2⟩ | succ _ => simp at hi'⟩
    | cons inp1 rest2 =>
      dsimp only at h
      cases hS : extractSingleSlice rank inp0.outputSlice with
      | some p =>
        rcases p with ⟨d, _⟩; simp only [hS] at h
        obtain ⟨es, hM, rfl⟩ := Option.map_eq_some_iff.mp h; obtain ⟨hlen, hall⟩ := list_mapM_option_eq_some_iff.mp hM
        refine ⟨(extractSingleSlice_spec hS).1, hlen.symm, fun i inp e hi he => ?_⟩
        have hg := hall i inp e hi he; split at hg <;> [skip; simp at hg]
        rename_i hOk; simp_bool at hOk
        cases hSi : extractSingleSlice rank inp.outputSlice with | none => simp [hSi] at hg | some q =>
        rcases q with ⟨d', e'⟩; simp only [hSi] at hg; split at hg <;> [skip; simp at hg]
        rename_i hdd; simp_bool at hdd; cases hg; subst hdd; exact ⟨hOk.1, hOk.2, rfl⟩
      | none =>
        simp only [hS] at h
        cases hC : extractSingleCrop rank inp0.outputCrop with | none => simp [hC] at h | some trip =>
        rcases trip with ⟨d, _, _⟩; simp only [hC] at h
        cases hVd : o.dims[d]? with | none => simp [hVd] at h | some vd =>
        simp only [hVd] at h
        obtain ⟨rs, hM, rfl⟩ := Option.map_eq_some_iff.mp h; obtain ⟨hlen, hall⟩ := list_mapM_option_eq_some_iff.mp hM
        refine ⟨(extractSingleCrop_spec hC).1, hlen.symm, vd, hVd, fun i inp r hi hr => ?_⟩
        have hg := hall i inp r hi hr; split at hg <;> [skip; simp at hg]
        rename_i hSl
        cases hCi : extractSingleCrop rank inp.outputCrop with | none => simp [hCi] at hg | some q =>
        rcases q with ⟨d', lo', hi'⟩; simp only [hCi] at hg; split at hg <;> [skip; simp at hg]
        rename_i hOk; simp_bool at hOk; cases hg; exact ⟨hSl, hOk.1 ▸ rfl, hOk.1 ▸ hOk.2⟩

end Slinky.Builder
