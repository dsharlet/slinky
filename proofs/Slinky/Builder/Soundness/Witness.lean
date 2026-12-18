/-
Functional witness construction (buildWitnessValMap).
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Input.IR
public import Slinky.Input.Semantics
public import Slinky.Output.IR
public import Slinky.Output.Semantics
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Sanitize
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze
public import Slinky.Builder.SlideFold
public import Slinky.Builder.Alias.Helpers
public import Slinky.Builder.InPlace.Refines
public import Slinky.Builder.Emit
public import Slinky.Builder.ViewLemmas
public import Slinky.Builder.Tactics

@[expose] public section

namespace Slinky.Builder

/-! ### Section 2: Functional Witness Construction (`buildWitnessValMap`) -/

/-- Default empty `MathBuf` fallback (never observed for declared buffers). -/
def emptyMathBuf : MathBuf :=
  { rank := 0, elemSize := 0, dims := [], data := fun _ => none }

/-- Validity of a functional valuation `valMap` for `spec` on `(rootEnv, inBufs, h₀)`. -/
def ValMapValid (opEnv : OpEnv) (spec : PipelineSpec) (rootEnv : Env)
    (inBufs : List BufferVal) (h₀ : Heap) (valMap : Var → Option MathBuf) : Prop :=
  (∀ (i : Nat) (v : Var) (ib : BufferVal),
    spec.inputs[i]? = some v → inBufs[i]? = some ib →
    valMap v = some (readMathBuf h₀ ib)) ∧
  (∀ (bExpr : BufferExpr) (cb : ConstBuffer),
    bExpr ∈ spec.buffers → bExpr.constant = some cb →
    valMap bExpr.sym = some (MathBuf.ofConst cb)) ∧
  (∀ f ∈ spec.funcs, FuncSatisfied opEnv rootEnv f valMap)

/-- Construct a witnessing functional valuation `valMap` by folding over `sched.order.reverse`
    (producers strictly before consumers). Sets internal/output `MathBuf.dims := []`. -/
def buildWitnessValMap (opEnv : OpEnv) (spec : PipelineSpec) (sched : ResolvedSchedule)
    (rootEnv : Env) (inBufs : List BufferVal) (h₀ : Heap) : Var → Option MathBuf :=
  let initVM : Var → Option MathBuf := fun sym =>
    match (spec.inputs.zip inBufs).find? (fun p => p.1 == sym) with
    | some (_, ib) => some (readMathBuf h₀ ib)
    | none =>
      match spec.findBuffer? sym with
      | some b => b.constant.map MathBuf.ofConst
      | none => none
  sched.order.reverse.foldl (fun vm fid =>
    match spec.findFunc? fid with
    | none => vm
    | some f =>
      let inMBs : List MathBuf := f.inputs.map fun inp => (vm inp.buffer).getD emptyMathBuf
      match f.kind with
      | .call opId scalarExprs _ =>
        match opEnv.ops opId, scalarExprs.mapM (evalPureInt opEnv.exprFns rootEnv) with
        | some opSpec, .ok scalars =>
          (f.outputs.zipIdx).foldl (fun vm' (o, j) =>
            let mb : MathBuf :=
              { rank := o.dims.length
                elemSize := 0
                dims := []
                data := fun c => opSpec scalars inMBs j c }
            fun x => if x == o.buffer then some mb else vm' x) vm
        | _, _ => vm
      | .copy _ isPadded =>
        f.outputs.foldl (fun vm' o =>
          let mb : MathBuf :=
            { rank := o.dims.length
              elemSize := 0
              dims := []
              data := fun c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip inMBs) o c }
          fun x => if x == o.buffer then some mb else vm' x) vm
  ) initVM

theorem idxOf?_reverse_lt {α : Type} [BEq α] [LawfulBEq α] {l : List α} {a b : α}
    {ia ib : Nat} (hnd : l.Nodup)
    (ha : idxOf? l a = some ia) (hb : idxOf? l b = some ib) (hlt : ia < ib) :
    ∃ ja jb : Nat, idxOf? l.reverse b = some jb ∧ idxOf? l.reverse a = some ja ∧ jb < ja := by
  have hRev : ∀ {x i}, idxOf? l x = some i → i < l.length ∧ idxOf? l.reverse x = some (l.length - 1 - i) :=
    fun {x i} hx => by
      obtain ⟨hi, hgx⟩ := List.getElem?_eq_some_iff.mp (idxOf?_some_getElem? hx)
      refine ⟨hi, idxOf?_eq_some_of_nodup (List.nodup_reverse.mpr hnd) ?_⟩
      rw [List.getElem?_eq_getElem (by simp; omega), List.getElem_reverse]
      simp [show l.length - 1 - (l.length - 1 - i) = i by omega, hgx]
  exact ⟨_, _, (hRev hb).2, (hRev ha).2, by have := (hRev ha).1; have := (hRev hb).1; omega⟩

section
variable {α : Type} {out : α → FuncOutput} {data : α → Coord → Option Val}

private def witnessSetOuts (xs : List α) (out : α → FuncOutput) (data : α → Coord → Option Val)
    (vm : Var → Option MathBuf) : Var → Option MathBuf :=
  xs.foldl (fun vm' a x => if x == (out a).buffer then
    some { rank := (out a).dims.length, elemSize := 0, dims := [], data := data a } else vm' x) vm

private theorem witnessSetOuts_pres {vm : Var → Option MathBuf} {x : Var} :
    ∀ {xs : List α}, (∀ a ∈ xs, (out a).buffer ≠ x) → witnessSetOuts xs out data vm x = vm x
  | [], _ => rfl
  | a :: rest, hne => by
    change witnessSetOuts rest out data _ x = vm x
    rw [witnessSetOuts_pres (fun b hb => hne b (List.mem_cons_of_mem _ hb))]
    simp [beq_false_of_ne (Ne.symm (hne a List.mem_cons_self))]

private theorem witnessSetOuts_get {vm : Var → Option MathBuf} :
    ∀ {xs : List α}, (xs.map fun a => (out a).buffer).Nodup → ∀ {a}, a ∈ xs →
      witnessSetOuts xs out data vm (out a).buffer =
        some { rank := (out a).dims.length, elemSize := 0, dims := [], data := data a }
  | [], _, _, ha => nomatch ha
  | _ :: rest, hnd, a, ha => by
    simp only [List.map_cons, List.nodup_cons] at hnd; change witnessSetOuts rest out data _ _ = _
    rcases List.mem_cons.mp ha with rfl | hmr
    · rw [witnessSetOuts_pres (fun b hb heq => hnd.1 (List.mem_map.mpr ⟨b, hb, heq⟩))]; simp
    · exact witnessSetOuts_get hnd.2 hmr
end

private theorem funcSatisfied_congr {opEnv : OpEnv} {rootEnv : Env} {g : Func} {vm vm' : Var → Option MathBuf}
    (hIn : ∀ inp ∈ g.inputs, vm' inp.buffer = vm inp.buffer) (hOut : ∀ og ∈ g.outputs, vm' og.buffer = vm og.buffer) :
    FuncSatisfied opEnv rootEnv g vm → FuncSatisfied opEnv rootEnv g vm'
  | ⟨inBs, hlen, hInG, hKind⟩ => ⟨inBs, hlen, fun i inp hi => hIn inp (List.mem_of_getElem? hi) ▸ hInG i inp hi, by
      cases hk : g.kind <;> rw [hk] at hKind
      · obtain ⟨opSpec, scalars, hop, hsc, hOuts⟩ := hKind
        exact ⟨opSpec, scalars, hop, hsc, fun j og hj => hOut og (List.mem_of_getElem? hj) ▸ hOuts j og hj⟩
      · exact fun og hog => hOut og hog ▸ hKind og hog⟩

private theorem split_nodup_idx {α : Type} [BEq α] [LawfulBEq α] {xs a b : List α} {x : α}
    (hnd : xs.Nodup) (hSplit : xs = a ++ x :: b) :
    x ∉ a ∧ (∀ {y i1 i2}, idxOf? xs y = some i1 → idxOf? xs x = some i2 → i1 < i2 → y ∈ a) ∧
    (∀ {y i1 i2}, y ∈ a → idxOf? xs x = some i1 → idxOf? xs y = some i2 → ¬ i1 < i2) := by
  have hIdxX : idxOf? xs x = some a.length := idxOf?_eq_some_of_nodup hnd (by rw [hSplit]; simp)
  refine ⟨fun hm => (List.nodup_append.mp (hSplit ▸ hnd)).2.2 x hm x List.mem_cons_self rfl,
    fun h1 h2 hlt => ?_, fun hm h1 h2 => ?_⟩
  · have hg := idxOf?_some_getElem? h1; rw [hIdxX, Option.some.injEq] at h2
    rw [hSplit, List.getElem?_append_left (by omega)] at hg; exact List.mem_of_getElem? hg
  · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hm
    have := idxOf?_eq_some_of_nodup hnd (by rw [hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk]); grind

section
variable {opEnv : OpEnv} {spec : PipelineSpec} {sched : ResolvedSchedule}
  {rootEnv : Env} {inBufs : List BufferVal} {h₀ : Heap}

private def WitnessInv (opEnv : OpEnv) (spec : PipelineSpec) (rootEnv : Env)
    (inBufs : List BufferVal) (h₀ : Heap) (done : List FuncId) (vm : Var → Option MathBuf) : Prop :=
  (∀ (i : Nat) v ib, spec.inputs[i]? = some v → inBufs[i]? = some ib → vm v = some (readMathBuf h₀ ib)) ∧
  (∀ bExpr cb, bExpr ∈ spec.buffers → bExpr.constant = some cb → vm bExpr.sym = some (MathBuf.ofConst cb)) ∧
  (∀ f ∈ spec.funcs, f.id ∈ done →
    FuncSatisfied opEnv rootEnv f vm ∧ ∀ o ∈ f.outputs, ∃ mb, vm o.buffer = some mb ∧ mb.dims = [])

private def witnessInitVM (spec : PipelineSpec) (inBufs : List BufferVal) (h₀ : Heap) : Var → Option MathBuf :=
  fun sym => match (spec.inputs.zip inBufs).find? (fun p => p.1 == sym) with
    | some (_, ib) => some (readMathBuf h₀ ib)
    | none => match spec.findBuffer? sym with | some b => b.constant.map MathBuf.ofConst | none => none

variable (hv : ResolvedValid spec sched) (hInLen : inBufs.length = spec.inputs.length)
include hv hInLen

private theorem witnessInitVM_inv :
    WitnessInv opEnv spec rootEnv inBufs h₀ [] (witnessInitVM spec inBufs h₀) := by
  refine ⟨fun i v ib hvi hib => ?_, fun bExpr cb hb hcb => ?_, by simp⟩
  · have hZipNd : ((spec.inputs.zip inBufs).map Prod.fst).Nodup := by
      rw [List.map_fst_zip (by omega)]; exact (List.nodup_append.mp (List.nodup_append.mp hv.ext_nodup).1).2.1
    obtain ⟨hi, hgi⟩ := List.getElem?_eq_some_iff.mp hvi; obtain ⟨_, hgb⟩ := List.getElem?_eq_some_iff.mp hib
    have hMem : (v, ib) ∈ spec.inputs.zip inBufs :=
      (by simp [List.getElem_zip, hgi, hgb] : (spec.inputs.zip inBufs)[i]'(by simp [hi, hInLen]) = (v, ib)) ▸ List.getElem_mem _
    simp [witnessInitVM, (list_find?_eq_some_of_nodup_key hZipNd).mpr ⟨hMem, rfl⟩]
  · have hfb := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩
    have hNotIn : (spec.inputs.zip inBufs).find? (fun p => p.1 == bExpr.sym) = none := List.find?_eq_none.mpr fun p hp heq => by
      obtain ⟨b', hfb', hnc', _⟩ := hv.inputs_valid bExpr.sym (beq_iff_eq.mp heq ▸ (List.of_mem_zip hp).1)
      cases Option.some.inj (hfb'.symm.trans hfb); simp [hcb] at hnc'
    simp [witnessInitVM, hNotIn, hfb, hcb]

private theorem witnessStep_setOuts_inv {α : Type} {xs : List α} {out : α → FuncOutput}
    {data : α → Coord → Option Val} {done rem : List FuncId} {fid : FuncId} {f : Func}
    {vm : Var → Option MathBuf} (hSplit : sched.order.reverse = done ++ fid :: rem)
    (hfMem : f ∈ spec.funcs) (hfId : f.id = fid)
    (hP0 : WitnessInv opEnv spec rootEnv inBufs h₀ done vm) (hMapOut : xs.map out = f.outputs)
    (hSatF : let vm' := witnessSetOuts xs out data vm; let inMBs := f.inputs.map fun inp => (vm inp.buffer).getD emptyMathBuf
      (∀ a ∈ xs, vm' (out a).buffer = some { rank := (out a).dims.length, elemSize := 0, dims := [], data := data a }) →
      (∀ (i : Nat) (inp : FuncInput), f.inputs[i]? = some inp → ∃ b, vm' inp.buffer = some b ∧ inMBs[i]? = some b) →
      FuncSatisfied opEnv rootEnv f vm') :
    WitnessInv opEnv spec rootEnv inBufs h₀ (done ++ [fid]) (witnessSetOuts xs out data vm) := by
  obtain ⟨hIn0, hConst0, hDone0⟩ := hP0
  obtain ⟨hNotInDone, hBefore, hNotAfter⟩ := split_nodup_idx (List.nodup_reverse.mpr hv.order_nodup) (hfId ▸ hSplit)
  have hBufNd : (xs.map fun a => (out a).buffer).Nodup :=
    (by rw [← hMapOut, List.map_map]; rfl : (xs.map fun a => (out a).buffer) = f.outputs.map (·.buffer)) ▸
      (List.nodup_flatMap.mp hv.all_out_bufs_nodup).1 f hfMem
  have hPres : ∀ x, (∀ o ∈ f.outputs, o.buffer ≠ x) → witnessSetOuts xs out data vm x = vm x :=
    fun x hx => witnessSetOuts_pres (fun a ha => hx (out a) (hMapOut ▸ List.mem_map.mpr ⟨a, ha, rfl⟩))
  have hGet : ∀ a ∈ xs, witnessSetOuts xs out data vm (out a).buffer = _ := fun a ha => witnessSetOuts_get hBufNd ha
  have hDepRev : ∀ {p} (_ : p ∈ spec.funcs) {q} (_ : q ∈ spec.funcs) {inp op},
      inp ∈ q.inputs → op ∈ p.outputs → op.buffer = inp.buffer →
      ∃ j1 j2, idxOf? sched.order.reverse p.id = some j1 ∧ idxOf? sched.order.reverse q.id = some j2 ∧ j1 < j2 :=
    fun {_} hp {_} hq {_ _} hinp hop heq => by
      obtain ⟨_, _, hi2, hi1, hlt⟩ := hv.order_dep _ hp _ hq ⟨_, hinp, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hp, _, hop, heq⟩⟩
      obtain ⟨j2, j1, hj1, hj2, hjlt⟩ := idxOf?_reverse_lt hv.order_nodup hi2 hi1 hlt; exact ⟨j1, j2, hj1, hj2, hjlt⟩
  refine ⟨fun i v ib hvi hib => ?_, fun bExpr cb hb hcb => ?_, fun g hg hgMem => ?_⟩
  · obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi); rw [hPres v (hNoOut f hfMem)]; exact hIn0 i v ib hvi hib
  · rw [hPres _ (fun o ho => (hv.buffers_disjoint_args_lets bExpr hb).2.2 (by simp [hcb]) f hfMem o ho)]; exact hConst0 bExpr cb hb hcb
  · rcases List.mem_append.mp hgMem with hgOld | hgNew
    · obtain ⟨hSatG, hDimsG⟩ := hDone0 g hg hgOld
      have hOutG : ∀ og ∈ g.outputs, witnessSetOuts xs out data vm og.buffer = vm og.buffer := fun og hog =>
        hPres _ fun o ho heq => hNotInDone ((Option.some.inj
          (((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩).symm.trans
            ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hg, og, hog, heq.symm⟩))) ▸ hgOld)
      have hInG : ∀ inp ∈ g.inputs, witnessSetOuts xs out data vm inp.buffer = vm inp.buffer := fun inp hinp =>
        hPres _ fun o ho heq => by obtain ⟨_, _, hj1, hj2, hlt⟩ := hDepRev hfMem hg hinp ho heq; exact hNotAfter hgOld hj1 hj2 hlt
      exact ⟨funcSatisfied_congr hInG hOutG hSatG, fun og hog => hOutG og hog ▸ hDimsG og hog⟩
    · cases Option.some.inj (((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hg, List.mem_singleton.mp hgNew⟩).symm.trans
        ((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hfMem, hfId⟩))
      refine ⟨hSatF hGet fun i inp hi => ?_, fun o ho => ?_⟩
      · obtain ⟨b, hb⟩ : ∃ b, vm inp.buffer = some b := by
          obtain ⟨bExpr, hfb, _, _, _, _, hSrc⟩ := hv.funcs_inputs_valid f hfMem inp (List.mem_of_getElem? hi)
          have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
          rcases hSrc with hIn | hConst | ⟨p, hp, op, hop, hopEq⟩
          · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hIn
            exact ⟨_, hIn0 k inp.buffer _ (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem (by omega))⟩
          · obtain ⟨cb, hcb⟩ := Option.isSome_iff_exists.mp hConst; exact ⟨_, hbMem.2 ▸ hConst0 bExpr cb hbMem.1 hcb⟩
          · obtain ⟨_, _, hj1, hj2, hlt⟩ := hDepRev hp hfMem (List.mem_of_getElem? hi) hop hopEq
            obtain ⟨mb, hmb, _⟩ := (hDone0 p hp (hBefore hj1 hj2 hlt)).2 op hop; exact ⟨mb, hopEq ▸ hmb⟩
        have hNotSelf : ∀ o ∈ f.outputs, o.buffer ≠ inp.buffer := fun o ho heq => by
          obtain ⟨_, _, hj1, hj2, _⟩ := hDepRev hfMem hfMem (List.mem_of_getElem? hi) ho heq; grind
        exact ⟨b, by rw [hPres _ hNotSelf, hb], by simp [hi, hb]⟩
      · obtain ⟨a, ha, rfl⟩ := List.mem_map.mp (hMapOut.symm ▸ ho); exact ⟨_, hGet a ha, rfl⟩
end

theorem buildWitnessValMap_valid {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (href : RefinesSound rtEnv opEnv spec)
    {rootEnv : Env} {inBufs : List BufferVal} {h₀ : Heap}
    (hInLen : inBufs.length = spec.inputs.length)
    (hCallScalars : ∀ f ∈ spec.funcs, ∀ opId scalarExprs attrs,
      f.kind = .call opId scalarExprs attrs →
      ∃ scalars, scalarExprs.mapM (evalPureInt opEnv.exprFns rootEnv) = .ok scalars) :
    let vm := buildWitnessValMap opEnv spec sched rootEnv inBufs h₀
    ValMapValid opEnv spec rootEnv inBufs h₀ vm ∧
    (∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, ∃ mb, vm o.buffer = some mb ∧ mb.dims = []) := by
  have hInv : WitnessInv opEnv spec rootEnv inBufs h₀ sched.order.reverse
      (buildWitnessValMap opEnv spec sched rootEnv inBufs h₀) := by
    unfold buildWitnessValMap
    apply foldl_inv (P := WitnessInv opEnv spec rootEnv inBufs h₀) sched.order.reverse
      (witnessInitVM spec inBufs h₀) (witnessInitVM_inv hv hInLen)
    intro done fid rem vm hSplit hP0
    obtain ⟨f, hfMem, hfId⟩ := (resolved_order_mem_iff hv fid).mp
      (List.mem_reverse.mp (hSplit ▸ List.mem_append_right _ List.mem_cons_self))
    dsimp only; rw [(findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hfMem, hfId⟩]
    cases hk : f.kind with
    | call opId scalarExprs attrs =>
      obtain ⟨opSpec, _, hop, _, _⟩ := href.ops_refine f hfMem opId scalarExprs attrs hk
      obtain ⟨scalars, hsc⟩ := hCallScalars f hfMem opId scalarExprs attrs hk
      simp only [hk, hop, hsc]
      refine witnessStep_setOuts_inv (xs := f.outputs.zipIdx) (out := Prod.fst)
        (data := fun (_, j) c => opSpec scalars _ j c) hv hInLen hSplit hfMem hfId hP0
        (List.ext_getElem (by simp) fun _ _ _ => by simp) fun hGet hInF => ⟨_, by simp, hInF, ?_⟩
      rw [hk]; refine ⟨opSpec, scalars, hop, hsc, fun j o hj => ?_⟩
      obtain ⟨hjLt, hEqO⟩ := List.getElem?_eq_some_iff.mp hj
      exact ⟨_, hGet _ ((by simp [List.getElem_zipIdx, hEqO] : f.outputs.zipIdx[j]'(by simp [hjLt]) = (o, j)) ▸ List.getElem_mem _), fun _ => rfl⟩
    | copy _ isPadded =>
      simp only [hk]
      refine witnessStep_setOuts_inv (xs := f.outputs) (out := id)
        (data := fun o c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip _) o c)
        hv hInLen hSplit hfMem hfId hP0 (by simp) fun hGet hInF => ⟨_, by simp, hInF, ?_⟩
      rw [hk]; exact fun o ho => ⟨_, hGet o ho, fun _ => rfl⟩
  have hAll f hf := hInv.2.2 f hf (List.mem_reverse.mpr (hv.order_mem f hf))
  exact ⟨⟨hInv.1, hInv.2.1, fun f hf => (hAll f hf).1⟩, fun f hf => (hAll f hf).2⟩

end Slinky.Builder
