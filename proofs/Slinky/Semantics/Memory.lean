/-
Logical coordinate-space heap, runtime values, environments, semaphores, and trace state.
Mirrors the runtime state managed by `slinky::eval_context` (`slinky/runtime/evaluate.{h,cc}`).
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer

@[expose] public section

namespace Slinky

/-- A single mutable heap allocation in logical coordinate space.
    Cells are addressed by `foldCoord dims allocCoord`, faithfully modeling
    unfolded storage, ring-buffer storage folding (`foldFactor > 0`), and
    broadcast dims (`stride = 0`). -/
structure Alloc where
  dims     : List DimVal
  elemSize : Int
  storage  : MemoryType := .automatic
  alive    : Bool := true
  cells    : Coord → Option Val

namespace Alloc

def empty (dims : List DimVal) (elemSize : Int) (storage : MemoryType := .automatic) : Alloc :=
  { dims := dims, elemSize := elemSize, storage := storage, alive := true, cells := fun _ => none }

def read (a : Alloc) (allocCoord : Coord) : Option Val :=
  a.cells (foldCoord a.dims allocCoord)

def write (a : Alloc) (allocCoord : Coord) (v : Val) : Alloc :=
  let key := foldCoord a.dims allocCoord
  { a with cells := fun k => if k == key then some v else a.cells k }

@[simp]
theorem read_write_eq (a : Alloc) (c : Coord) (v : Val) :
    (a.write c v).read c = some v := by
  simp [read, write]

theorem read_write_ne (a : Alloc) {c₁ c₂ : Coord} (v : Val)
    (hne : foldCoord a.dims c₁ ≠ foldCoord a.dims c₂) :
    (a.write c₁ v).read c₂ = a.read c₂ := by
  simp [read, write, Ne.symm hne]

end Alloc

/-- Mutable heap mapping each `AllocId` (index into `allocs`) to its `Alloc`. -/
structure Heap where
  allocs : List Alloc := []

namespace Heap

def empty : Heap := ⟨[]⟩

def get? (h : Heap) (id : AllocId) : Option Alloc :=
  h.allocs[id.id]?

def isLive (h : Heap) (id : AllocId) : Bool :=
  match h.get? id with
  | some a => a.alive
  | none => false

/-- Allocate a fresh uninitialized buffer on the heap. -/
def alloc (h : Heap) (dims : List DimVal) (elemSize : Int)
    (storage : MemoryType := .automatic) : AllocId × BufferVal × Heap :=
  let id : AllocId := ⟨h.allocs.length⟩
  let a := Alloc.empty dims elemSize storage
  let b : BufferVal :=
    { backing := .alloc id
      elemSize := elemSize
      dims := dims
      coordMap := CoordMap.identity dims.length }
  (id, b, ⟨h.allocs ++ [a]⟩)

/-- Allocate a fresh buffer initialized with `init` (convenient for test inputs and setup). -/
def allocInit (h : Heap) (dims : List DimVal) (elemSize : Int)
    (init : Coord → Option Val) (storage : MemoryType := .automatic) :
    AllocId × BufferVal × Heap :=
  let id : AllocId := ⟨h.allocs.length⟩
  let a : Alloc :=
    { dims := dims
      elemSize := elemSize
      storage := storage
      alive := true
      cells := fun key => init key }
  let b : BufferVal :=
    { backing := .alloc id
      elemSize := elemSize
      dims := dims
      coordMap := CoordMap.identity dims.length }
  (id, b, ⟨h.allocs ++ [a]⟩)

/-- Mark an allocation as freed (`free` intrinsic or exiting an `allocate` scope).
    Returns `none` on invalid id or double-free. -/
def free (h : Heap) (id : AllocId) : Option Heap :=
  match h.allocs[id.id]? with
  | some a =>
    if a.alive then
      some ⟨h.allocs.set id.id { a with alive := false }⟩
    else
      none
  | none => none

/-- Mark an allocation freed if still alive (used on `allocate` scope exit when
    `insert_early_free` may have already freed the allocation inside the body). -/
def freeIfAlive (h : Heap) (id : AllocId) : Heap :=
  match h.allocs[id.id]? with
  | some a =>
    if a.alive then ⟨h.allocs.set id.id { a with alive := false }⟩ else h
  | none => h

/-- Read a value from a `BufferVal` at logical view coordinate `c`. -/
def readBuf (h : Heap) (b : BufferVal) (c : Coord) : Option Val :=
  if !b.containsCoord c then none
  else
    let allocCoord := b.toAllocCoord c
    match b.backing with
    | .none => none
    | .const cb => cb.read allocCoord
    | .alloc id =>
      match h.get? id with
      | some a => if a.alive then a.read allocCoord else none
      | none => none

/-- Write a value into a mutable `BufferVal` at logical view coordinate `c`. -/
def writeBuf (h : Heap) (b : BufferVal) (c : Coord) (v : Val) : Option Heap :=
  if !b.containsCoord c then none
  else
    let allocCoord := b.toAllocCoord c
    match b.backing with
    | .none => none
    | .const _ => none
    | .alloc id =>
      match h.get? id with
      | some a =>
        if a.alive then
          some ⟨h.allocs.set id.id (a.write allocCoord v)⟩
        else
          none
      | none => none

/-- Frame condition: every allocation present in `h₁` whose id is not in `modified`
    is completely unchanged in `h₂` (same metadata, liveness, and cell contents). -/
def SameOutside (modified : List AllocId) (h₁ h₂ : Heap) : Prop :=
  ∀ (id : AllocId) (a : Alloc),
    id ∉ modified →
    h₁.get? id = some a →
    h₂.get? id = some a

theorem get?_alloc_self (h : Heap) (dims : List DimVal) (elemSize : Int)
    (storage : MemoryType) :
    let (id, _, h') := h.alloc dims elemSize storage
    h'.get? id = some (Alloc.empty dims elemSize storage) := by
  simp [alloc, get?]

theorem get?_alloc_old (h : Heap) (dims : List DimVal) (elemSize : Int)
    (storage : MemoryType) {id : AllocId} (hid : id.id < h.allocs.length) :
    (h.alloc dims elemSize storage).2.2.get? id = h.get? id := by
  simp [alloc, get?, List.getElem?_append_left hid]

theorem readBuf_writeBuf_other_alloc (h : Heap) {b₁ b₂ : BufferVal}
    {id₁ id₂ : AllocId} (hb₁ : b₁.backing = .alloc id₁) (hb₂ : b₂.backing = .alloc id₂)
    (hne : id₁ ≠ id₂) (c₁ c₂ : Coord) (v : Val) {h' : Heap}
    (hw : h.writeBuf b₁ c₁ v = some h') :
    h'.readBuf b₂ c₂ = h.readBuf b₂ c₂ := by
  unfold writeBuf at hw
  split at hw
  · simp at hw
  · rw [hb₁] at hw
    cases hget : h.get? id₁ with
    | none => simp [hget] at hw
    | some a =>
      simp only [hget] at hw
      split at hw
      · simp only [Option.some.injEq] at hw
        subst hw
        unfold readBuf
        split
        · rfl
        · rw [hb₂]
          have hne_id : id₁.id ≠ id₂.id := fun heq => hne (by cases id₁; cases id₂; simp_all)
          simp [get?, List.getElem?_set_ne hne_id]
      · simp at hw

theorem sameOutside_refl (modified : List AllocId) (h : Heap) :
    SameOutside modified h h := by
  intro _ _ _ ha; exact ha

theorem sameOutside_trans {modified : List AllocId} {h₁ h₂ h₃ : Heap}
    (h12 : SameOutside modified h₁ h₂) (h23 : SameOutside modified h₂ h₃) :
    SameOutside modified h₁ h₃ := by
  intro id a hnot ha
  exact h23 id a hnot (h12 id a hnot ha)

theorem sameOutside_mono {m₁ m₂ : List AllocId} {h₁ h₂ : Heap}
    (hsub : ∀ id, id ∈ m₁ → id ∈ m₂) (h : SameOutside m₁ h₁ h₂) :
    SameOutside m₂ h₁ h₂ := by
  intro id a hnot ha
  exact h id a (fun hm => hnot (hsub id hm)) ha

end Heap

/-- Tagged runtime values stored in `eval_context` (`slinky::eval_context`). -/
inductive RuntimeVal where
  | int  (n : Int)
  | buf  (b : BufferVal)
  | ptr  (p : Option BufPtr)
  | task (tid : TaskId)
  deriving DecidableEq, Repr

namespace RuntimeVal

def asInt? : RuntimeVal → Option Int
  | .int n => some n
  | _ => none

def asBuf? : RuntimeVal → Option BufferVal
  | .buf b => some b
  | _ => none

def asPtr? : RuntimeVal → Option (Option BufPtr)
  | .ptr p => some p
  | _ => none

def asTask? : RuntimeVal → Option TaskId
  | .task tid => some tid
  | _ => none

/-- Truthiness of a runtime value:
    - integers: `n ≠ 0`
    - buffers: always truthy when bound (matches `check(expr(b->sym()) != 0)` for non-null `raw_buffer*`)
    - element pointers: truthy iff `some _`
    - tasks: always truthy -/
def isTruthy : RuntimeVal → Bool
  | .int n => n != 0
  | .buf _ => true
  | .ptr p => p.isSome
  | .task _ => true

end RuntimeVal

/-- Lexical variable environment mapping `Var` to `RuntimeVal`. -/
abbrev Env := Var → Option RuntimeVal

namespace Env

def empty : Env := fun _ => none

def set (env : Env) (v : Var) (val : RuntimeVal) : Env :=
  fun x => if x == v then some val else env x

def setMany (env : Env) (bindings : List (Var × RuntimeVal)) : Env :=
  bindings.foldl (fun e (v, val) => e.set v val) env

def lookupInt (env : Env) (v : Var) : Option Int :=
  (env v).bind RuntimeVal.asInt?

def lookupBuf (env : Env) (v : Var) : Option BufferVal :=
  (env v).bind RuntimeVal.asBuf?

/-- Restrict an environment to only the variables in `captured` (models `let_stmt.is_closure`
    context initialization in `init_context`, `slinky/runtime/evaluate.cc`). -/
def restrict (env : Env) (captured : List Var) : Env :=
  fun x => if x ∈ captured then env x else none

@[simp]
theorem set_same (env : Env) (v : Var) (val : RuntimeVal) :
    (env.set v val) v = some val := by
  simp [set]

theorem set_ne (env : Env) {v x : Var} (val : RuntimeVal) (hne : x ≠ v) :
    (env.set v val) x = env x := by
  simp [set, hne]

end Env

/-- Ghost trace event emitted by `trace_begin` and `trace_end` intrinsics. -/
inductive TraceEvent where
  | begin (namePtr : Option BufPtr) (token : Nat)
  | end_  (token : Nat)
  deriving DecidableEq, Repr

/-- Counting semaphore state indexed by logical element address (`BufPtr`). -/
abbrev Semaphores := BufPtr → Int

namespace Semaphores

def empty : Semaphores := fun _ => 0

def set (s : Semaphores) (p : BufPtr) (count : Int) : Semaphores :=
  fun q => if q == p then count else s q

def add (s : Semaphores) (p : BufPtr) (delta : Int) : Semaphores :=
  fun q => if q == p then s q + delta else s q

end Semaphores

/-- Shared mutable runtime state across expression and statement evaluation. -/
structure RuntimeState where
  heap           : Heap := Heap.empty
  sems           : Semaphores := Semaphores.empty
  trace          : List TraceEvent := []
  nextTraceToken : Nat := 0

namespace RuntimeState

def ofHeap (h : Heap) : RuntimeState :=
  { heap := h }

end RuntimeState

end Slinky
