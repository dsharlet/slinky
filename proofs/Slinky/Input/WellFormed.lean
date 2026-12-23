/-
Well-formedness predicates and schedule validity invariants for the Input IR.
Mirrors the DAG and `loop_nest` validity constraints checked in `slinky/builder/pipeline.{h,cc}`.
-/

module

public import Slinky.Input.IR

@[expose] public section

namespace Slinky

namespace LoopNest

/-- A `LoopNest` forms a valid tree rooted at `0` when every loop node `i` (with `LoopRef = i + 1`)
    has `parent < i + 1` (guarantees acyclicity), non-empty tiled `dims`, and all `placements` and
    `stores` reference valid `LoopRef`s. -/
structure TreeWellFormed (nest : LoopNest) : Prop where
  parent_lt :
    ∀ (i : Nat) (node : LoopNode),
      nest.loops[i]? = some node → node.parent < i + 1
  dims_nonempty :
    ∀ (node : LoopNode), node ∈ nest.loops → node.dims ≠ []
  placements_valid :
    ∀ (p : Var × LoopRef), p ∈ nest.placements → p.2 < nest.size
  stores_valid :
    ∀ (s : Var × LoopRef), s ∈ nest.stores → s.2 < nest.size

/-- Inductive ancestor relation on a `LoopNest` tree. -/
inductive Ancestor (nest : LoopNest) : LoopRef → LoopRef → Prop where
  | refl (r : LoopRef) : Ancestor nest r r
  | step {a b : LoopRef} (hb : b ≠ 0) (h : Ancestor nest a (nest.parentOf b)) :
      Ancestor nest a b

theorem Ancestor.trans {nest : LoopNest} {a b c : LoopRef}
    (hab : Ancestor nest a b) (hbc : Ancestor nest b c) :
    Ancestor nest a c := by
  induction hbc with
  | refl => exact hab
  | step hc _ ih => exact Ancestor.step hc ih

theorem parentOf_lt {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {r : LoopRef} (hr0 : r ≠ 0) (hr : r < nest.size) :
    nest.parentOf r < r := by
  have hpos : 0 < r := Nat.pos_of_ne_zero hr0
  have hidx : r - 1 < nest.loops.length := by
    have : r - 1 + 1 < nest.loops.length + 1 := by
      rw [Nat.sub_add_cancel hpos]; exact hr
    exact Nat.lt_of_succ_lt_succ this
  have hget : nest.loops[r - 1]? = some nest.loops[r - 1] := List.getElem?_eq_getElem hidx
  have hlt : nest.loops[r - 1].parent < r - 1 + 1 := hwf.parent_lt (r - 1) nest.loops[r - 1] hget
  rw [Nat.sub_add_cancel hpos] at hlt
  unfold parentOf get?
  simp only [hr0, beq_iff_eq, ↓reduceIte, hget]
  exact hlt

theorem root_ancestor {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {r : LoopRef} (hr : r < nest.size) :
    Ancestor nest 0 r := by
  induction r using Nat.strong_induction_on with
  | ind r ih =>
    by_cases hr0 : r = 0
    · subst hr0; exact Ancestor.refl 0
    · have hplt : nest.parentOf r < r := parentOf_lt hwf hr0 hr
      have hpsz : nest.parentOf r < nest.size := Nat.lt_trans hplt hr
      exact Ancestor.step hr0 (ih (nest.parentOf r) hplt hpsz)

end LoopNest

/-- Producer-consumer edge `f₁ → f₂` between two `Func`s in a `PipelineSpec`:
    `f₁` produces some buffer that `f₂` consumes. -/
def FuncDep (spec : PipelineSpec) (f₁ f₂ : Func) : Prop :=
  f₁ ∈ spec.funcs ∧ f₂ ∈ spec.funcs ∧
    ∃ (o : FuncOutput) (inp : FuncInput),
      o ∈ f₁.outputs ∧ inp ∈ f₂.inputs ∧ o.buffer = inp.buffer

/-- Structural well-formedness of the functional graph in `PipelineSpec`. -/
structure GraphWellFormed (spec : PipelineSpec) : Prop where
  /-- Buffer symbols are unique. -/
  buf_syms_nodup : (spec.buffers.map (·.sym)).Nodup
  /-- Func IDs are unique. -/
  func_ids_nodup : (spec.funcs.map (·.id)).Nodup
  /-- All pipeline inputs refer to declared buffers. -/
  inputs_declared : ∀ v ∈ spec.inputs, ∃ b ∈ spec.buffers, b.sym = v
  /-- All pipeline outputs refer to declared buffers. -/
  outputs_declared : ∀ v ∈ spec.outputs, ∃ b ∈ spec.buffers, b.sym = v
  /-- All func inputs and outputs refer to declared buffers. -/
  func_inputs_declared :
    ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs, ∃ b ∈ spec.buffers, b.sym = inp.buffer
  func_outputs_declared :
    ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, ∃ b ∈ spec.buffers, b.sym = o.buffer
  /-- Every buffer has at most one producer `Func`. -/
  unique_producer :
    ∀ f₁ ∈ spec.funcs, ∀ f₂ ∈ spec.funcs, ∀ o₁ ∈ f₁.outputs, ∀ o₂ ∈ f₂.outputs,
      o₁.buffer = o₂.buffer → f₁.id = f₂.id
  /-- Pipeline inputs and constant buffers have no producer. -/
  inputs_no_producer :
    ∀ v ∈ spec.inputs, ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, o.buffer ≠ v
  constants_no_producer :
    ∀ b ∈ spec.buffers, b.constant.isSome →
      ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, o.buffer ≠ b.sym
  /-- Every non-input, non-constant buffer referenced as an output or func input has a producer. -/
  all_used_defined :
    ∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.constant.isNone →
      (b.sym ∈ spec.outputs ∨ ∃ f ∈ spec.funcs, ∃ inp ∈ f.inputs, inp.buffer = b.sym) →
      ∃ f ∈ spec.funcs, ∃ o ∈ f.outputs, o.buffer = b.sym
  /-- Acyclicity of the producer-consumer DAG, witnessed by a strict topological rank. -/
  acyclic : ∃ rank : FuncId → Nat, ∀ f₁ f₂, FuncDep spec f₁ f₂ → rank f₁.id < rank f₂.id
  /-- Structural invariants on copy funcs (matches `pipeline.cc` lines 228, 261–266). -/
  copy_invariants :
    ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
      f.outputs.length = 1 ∧
      (isPadded = true → f.inputs.length = 2) ∧
      ∀ inp ∈ f.inputs, ∀ iv ∈ inp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e

/-- Validity constraints for a `LoopNest` schedule against a `PipelineSpec`,
    matching `slinky/builder/pipeline.h` lines 408–418. -/
structure LoopNestScheduleValid (spec : PipelineSpec) (nest : LoopNest) : Prop where
  tree_wf : nest.TreeWellFormed
  /-- Every `(buf, dim)` entry in a loop references a produced buffer and one of its output dims. -/
  tiled_dims_exist :
    ∀ node ∈ nest.loops, ∀ od ∈ node.dims,
      ∃ f ∈ spec.funcs, ∃ o ∈ f.outputs, o.buffer = od.buf ∧ od.dim ∈ o.dims
  /-- All loops tiling outputs of a single `func` lie on one root-to-leaf chain
      (comparable under `Ancestor`). -/
  func_tiling_chain :
    ∀ f ∈ spec.funcs, ∀ r₁ r₂ : LoopRef, ∀ n₁ n₂ : LoopNode,
      nest.get? r₁ = some n₁ → nest.get? r₂ = some n₂ →
      (∃ od₁ ∈ n₁.dims, ∃ o₁ ∈ f.outputs, o₁.buffer = od₁.buf) →
      (∃ od₂ ∈ n₂.dims, ∃ o₂ ∈ f.outputs, o₂.buffer = od₂.buf) →
      nest.Ancestor r₁ r₂ ∨ nest.Ancestor r₂ r₁
  /-- Any explicit `place(buf, at)` lies at or inside every loop tiling `buf`'s producer `func`,
      and siblings of a multi-output `func` agree if both placed. -/
  place_inside_tiling :
    ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, ∀ atLoop : LoopRef,
      nest.placedAt o.buffer = some atLoop →
      ∀ r : LoopRef, ∀ node : LoopNode, nest.get? r = some node →
        (∃ od ∈ node.dims, ∃ o' ∈ f.outputs, o'.buffer = od.buf) →
        nest.Ancestor r atLoop

/-- Complete well-formedness predicate for a `PipelineSpec`. -/
def PipelineSpec.WellFormed (spec : PipelineSpec) : Prop :=
  GraphWellFormed spec ∧ LoopNestScheduleValid spec spec.loops

end Slinky
