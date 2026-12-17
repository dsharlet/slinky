# Formal Semantics of Slinky

This directory contains a Lean 4 formalization of the two intermediate representations on either side of Slinky's `build_pipeline`:

```math
\text{Input IR}\;(\mathtt{PipelineSpec} = \text{functional DAG} + \mathtt{LoopNest}) \;\xrightarrow{\;\mathtt{build\_pipeline}\;}\; \text{Output IR}\;(\mathtt{Pipeline} = \text{imperative }\mathtt{Stmt})
```

This document explains the mathematical model, syntax, operational and denotational semantics, and compiler correctness contracts formalized across the `Slinky` Lean library.

---

## Quickstart

Requires `elan` (configured via [`lean-toolchain`](lean-toolchain) to `leanprover/lean4:v4.36.0`).

```bash
cd proofs
lake exe cache get                            # download prebuilt Mathlib oleans (first time only)
lake build --wfail                            # type-check the entire formalization (warnings fail)
lake test                                     # run the executable semantics test suite
lake env lean --run scripts/check_axioms.lean # audit every Slinky.* declaration for standard axioms
```

---

## 1. Modeling Principles

Several deliberate abstractions keep proofs tractable while preserving 1-to-1 AST parity with C++ Slinky (`slinky/builder/pipeline.h`, `slinky/runtime/{expr,stmt,buffer,evaluate,pipeline}.h`):

1. **Unbounded mathematical integers ($\mathbb{Z}$)**: Index expressions, buffer bounds, strides, fold factors, and cell values use Lean's `Int` ($\mathbb{Z}$) with Slinky's Euclidean division/modulo conventions rather than wrapping 64-bit integers.
2. **Logical coordinate-space memory**: Instead of flat byte arrays with raw pointer arithmetic, each heap allocation maps *folded logical coordinates* to optional element values (`Coord -> Option Val`), while each buffer view carries an explicit affine coordinate map $\Phi : \mathbb{Z}^r \to \mathbb{Z}^{r_{\text{alloc}}}$. This faithfully models zero-copy crops, slices, transposes, `make_buffer` offsets, broadcasts, and ring-buffer storage folding without byte-aliasing boilerplate.
3. **Detached `LoopNest` scheduling**: `Func` nodes in the Input IR are purely functional (the deprecated per-`func` scheduling directives `func::loops`, `func::compute_at`, and `buffer_expr::store_at` are omitted). All tiling, compute placement, and storage placement live in a detached `LoopNest` tree.
4. **Direct `copy_stmt` semantics**: Although the C++ runtime expects `copy_stmt` to be lowered before execution (via `alias_copies` / `implement_copies`), giving `copy_stmt` direct mathematical semantics lets `build_pipeline` be verified independently of copy-lowering optimizations.
5. **Dual sequential and concurrent Output semantics**: The Output IR has both a sequential big-step relation (`EvalStmt`, paired with a fuel-bounded executable interpreter `execStmt`) for structural induction proofs and a concurrent small-step interleaving semantics (`ConcStep`) modeling parallel loops, `let_stmt` closures, `async`/`wait_for`, and atomic counting semaphores.

---

## 2. Core Domains

### 2.1 Slinky Arithmetic ([`Slinky/Core/Arithmetic.lean`](Slinky/Core/Arithmetic.lean))

Slinky uses Euclidean integer division and modulo (`slinky/base/arithmetic.h`), explicitly defining both operations to return $0$ when the divisor is $0$:

$$
\mathrm{div}_S(a, b) = \begin{cases}
  0 & \text{if } b = 0 \\
  \lfloor a / b \rfloor_E & \text{if } b \neq 0
\end{cases}
\qquad
\mathrm{mod}_S(a, b) = \begin{cases}
  0 & \text{if } b = 0 \\
  a - b \cdot \mathrm{div}_S(a, b) & \text{if } b \neq 0
\end{cases}
$$

For all $b \neq 0$, Euclidean division satisfies the fundamental invariants:

$$
b \cdot \mathrm{div}_S(a, b) + \mathrm{mod}_S(a, b) = a, \qquad 0 \le \mathrm{mod}_S(a, b) < |b|.
$$

> **Note:** Lean's built-in `Int.emod` satisfies `a % 0 = a`, whereas Slinky defines `euclidean_mod(a, 0) = 0`. `slinkyMod` explicitly handles `b = 0` to match C++.

Derived operations match `slinky/base/arithmetic.h`:

$$
\begin{aligned}
\mathrm{floorDiv}(a, b) &= \mathrm{div}_S(a, b), &
\mathrm{ceilDiv}(a, b) &= \mathrm{div}_S(a + b - 1, b), \\
\mathrm{alignUp}(x, n) &= \mathrm{ceilDiv}(x, n) \cdot n, &
\mathrm{alignDown}(x, n) &= \mathrm{floorDiv}(x, n) \cdot n.
\end{aligned}
$$

Booleans are encoded as integers via $\mathrm{toBool}(x) \iff (x \neq 0)$ and $\mathrm{ofBool}(\text{true}) = 1$, $\mathrm{ofBool}(\text{false}) = 0$.

**Ring-Buffer Injectivity** (`eq_of_slinkyMod_eq_of_dist_lt`): The key arithmetic lemma underpinning folded storage correctness states that any two coordinates strictly within distance $b > 0$ cannot collide modulo $b$:

$$
b > 0 \;\land\; |x - y| < b \;\land\; \mathrm{mod}_S(x, b) = \mathrm{mod}_S(y, b) \;\implies\; x = y.
$$

### 2.2 Intervals and Boxes ([`Slinky/Core/Interval.lean`](Slinky/Core/Interval.lean))

A closed integer interval is a pair $I = [a, b] \in \mathbb{Z} \times \mathbb{Z}$ with membership $x \in I \iff a \le x \le b$. When $b < a$, $I$ is empty ($|I| = 0$); otherwise $|I| = b - a + 1$. A $k$-dimensional box is a list of intervals $B = [I_0, \dots, I_{k-1}]$ with coordinate membership $\vec{c} \in B \iff \forall i < k,\; c_i \in I_i$.

Intersection is defined pointwise by $[a_1, b_1] \cap [a_2, b_2] = [\max(a_1, a_2), \min(b_1, b_2)]$, and `Box.allCoords` enumerates the finite Cartesian product of a box's coordinate intervals (verified by `Box.mem_allCoords_iff`).

### 2.3 Logical Coordinate-Space Buffers ([`Slinky/Core/Buffer.lean`](Slinky/Core/Buffer.lean))

#### Dimensions and Storage Folding

Each concrete dimension $d = (\min, \max, \text{stride}, \text{fold}) \in \mathbb{Z}^4$ (`DimVal`, mirroring `slinky::dim`) has:

- **Extent**: $\mathrm{extent}(d) = \max(0, d.\max - d.\min + 1)$.
- **Broadcast**: $d$ is a canonical broadcast dimension when $d = (0, 0, 0, 0)$ (`DimVal.broadcast`). Dimensions beyond a buffer's explicit rank are implicitly broadcast.
- **Containment**: Broadcast dimensions contain every integer:

  $$
  \mathrm{Contains}(d, x) \;\iff\; (d.\text{stride} = 0) \;\lor\; (d.\min \le x \le d.\max).
  $$

- **Allocation extent**: $\mathrm{allocExtent}(d) = d.\text{fold}$ if $d.\text{fold} > 0$, else $\mathrm{extent}(d)$.
- **Per-axis storage slot**:

  $$
  \mathrm{slot}(d, x) = \begin{cases}
    0 & \text{if } d.\text{stride} = 0 \quad (\text{broadcast}) \\
    \mathrm{mod}_S(x, d.\text{fold}) & \text{if } d.\text{stride} \neq 0 \land d.\text{fold} > 0 \quad (\text{folded ring buffer}) \\
    x & \text{if } d.\text{stride} \neq 0 \land d.\text{fold} \le 0 \quad (\text{unfolded})
  \end{cases}
  $$

For an allocation with dimensions $\vec{d} = [d_0, \dots, d_{m-1}]$, the storage key of a logical allocation coordinate $\vec{c}$ is:

$$
\mathrm{foldCoord}(\vec{d}, \vec{c}) = \big[\mathrm{slot}(d_0, c_0),\, \dots,\, \mathrm{slot}(d_{m-1}, c_{m-1})\big].
$$

Trailing canonical broadcast dimensions are stripped by `dropTrailingBroadcasts` during `allocate`, `make_buffer`, and `transpose`, matching `slinky/runtime/evaluate.cc`.

#### Buffer Descriptors and View Transformations

A runtime buffer descriptor (`BufferVal`, mirroring `slinky::raw_buffer`) is a tuple:

$$
b = (\text{backing},\; \text{elemSize},\; \vec{d},\; \Phi)
$$

where:
- $\text{backing} \in \{\,\mathsf{none},\; \mathsf{alloc}(id),\; \mathsf{const}(cb)\,\}$ (`BufBacking`) distinguishes null/empty/metadata-only buffers, mutable heap allocations, and immutable constant buffers (`ConstBuffer`).
- $\text{elemSize} \in \mathbb{Z}$ is the element size in bytes.
- $\vec{d} = [d_0, \dots, d_{r-1}]$ are the view's dimension descriptors ($r = \mathrm{rank}(b)$).
- $\Phi = [e_0, \dots, e_{m-1}]$ (`CoordMap`) is a list of affine expressions (`AxisExpr`), one per backing allocation axis, where each $e_j(\vec{c}) = o_j + \sum_{(k, s) \in T_j} s \cdot c_k$.

A view coordinate $\vec{c}$ lies inside $b$ ($\mathrm{ContainsCoord}(b, \vec{c})$) iff $\forall i < r,\; \mathrm{Contains}(d_i, c_i)$, and maps to backing allocation coordinate $\Phi(\vec{c}) = [e_0(\vec{c}), \dots, e_{m-1}(\vec{c})]$.

All Slinky view operations act purely on descriptors without copying memory:

- **Clone** (`clone`): Identity on the descriptor (shares backing and $\Phi$).
- **Crop dimension** (`cropDim` on $(b, k, lo, hi)$): For $k < \mathrm{rank}(b)$, clamps $d_k$ to $[\max(lo, d_k.\min),\, \min(hi, d_k.\max)]$. If the resulting interval is empty ($\max' < \min'$), sets $\text{backing} := \mathsf{none}$. Leaves $\Phi$ unchanged. (`cropBuffer` folds `cropDim` across all specified axes.)
- **Slice dimension** (`sliceDim` on $(b, k, v)$): For $k < \mathrm{rank}(b)$, removes $d_k$ from $\vec{d}$ (reducing rank by $1$), substitutes $c_k \mapsto v$ and shifts indices $j > k$ down by $1$ in $\Phi$, and sets $\text{backing} := \mathsf{none}$ if $\neg\mathrm{Contains}(d_k, v)$. (`sliceBuffer` slices from highest axis index to lowest so lower indices stay aligned.)
- **Transpose** (`transpose` on $(b, \pi)$): Given $\pi = [p_0, \dots, p_{r'-1}]$ with $p_i \in \mathbb{N} \cup \{\bot\}$ ($\bot$ denotes `transpose::new_dim`), builds raw dimensions $d'_i = d_{p_i}$ (or `DimVal.broadcast` for $\bot$), drops trailing broadcasts, and re-indexes $\Phi$ so old coordinate $c_k$ maps to $\sum_{\pi_i = k} c'_i$ (or default coordinate $0$ for broadcast/folded dims, $d_k.\min$ for unfolded dims, if $k$ is dropped).
- **Element pointer** (`bufferAt` on $(b, \vec{a})$): Returns $\mathsf{none}$ if $b$ is null or any provided $a_i$ is out of bounds; otherwise fills omitted slots with $0$ (broadcast/folded) or $d_i.\min$ (unfolded) and returns $\langle b.\text{backing},\, \Phi(\vec{c}_{\text{full}}) \rangle \in \mathsf{BufPtr}$.
- **Make buffer** (`buildMakeBufferVal`): Wraps a `BufPtr` (shifting unfolded axes $d$ by $\text{offset}_d - d.\min$ and keeping folded axes at $c_d$) or produces a null/metadata-only buffer when `base` is omitted or null.

---

## 3. Runtime State and Expression Semantics

### 3.1 Heap and Runtime State ([`Slinky/Semantics/Memory.lean`](Slinky/Semantics/Memory.lean))

A mutable heap allocation (`Alloc`) is $A = (\vec{d}_A, \text{elemSize}, \text{storage}, \text{alive}, M)$ where $M : \mathsf{Coord} \to \mathsf{Option}\;\mathbb{Z}$ maps folded storage keys to cell values. Reading and writing an allocation automatically fold coordinates:

$$
\mathrm{read}_A(\vec{c}) = M(\mathrm{foldCoord}(\vec{d}_A, \vec{c})),
\qquad
\mathrm{write}_A(\vec{c}, v) = A\big[M \mapsto M[\mathrm{foldCoord}(\vec{d}_A, \vec{c}) \mapsto \mathsf{some}\;v]\big].
$$

A heap $H$ (`Heap`) is a list of allocations indexed by `AllocId` (never compacted, so freed IDs remain tombstoned with $\text{alive} = \text{false}$). Reading a buffer $b$ at view coordinate $\vec{c}$ in heap $H$ proceeds through four stages:

$$
\mathrm{readBuf}(H, b, \vec{c}) = \begin{cases}
  \mathsf{none} & \text{if } \neg\mathrm{ContainsCoord}(b, \vec{c}) \lor b.\text{backing} = \mathsf{none} \\
  \mathrm{read}_{cb}(\Phi_b(\vec{c})) & \text{if } b.\text{backing} = \mathsf{const}(cb) \\
  \mathrm{read}_A(\Phi_b(\vec{c})) & \text{if } b.\text{backing} = \mathsf{alloc}(id) \land H[id] = \mathsf{some}\;A \land A.\text{alive} \\
  \mathsf{none} & \text{otherwise (dangling or freed)}
\end{cases}
$$

Writing $\mathrm{writeBuf}(H, b, \vec{c}, v)$ succeeds only when $\mathrm{ContainsCoord}(b, \vec{c})$ and $b.\text{backing} = \mathsf{alloc}(id)$ with $H[id] = \mathsf{some}\;A$ live, updating $H[id] \mapsto \mathrm{write}_A(\Phi_b(\vec{c}), v)$.

The heap frame predicate $\mathrm{SameOutside}(W, H_1, H_2)$ asserts that every allocation present in $H_1$ whose ID is not in $W$ is completely unchanged (metadata, liveness, and cell contents) in $H_2$:

$$
\mathrm{SameOutside}(W, H_1, H_2) \;\iff\; \forall id, A,\; id \notin W \land H_1[id] = \mathsf{some}\;A \;\implies\; H_2[id] = \mathsf{some}\;A.
$$

The full shared runtime state (`RuntimeState`) is a 4-tuple:

$$
\sigma = (H,\; S,\; \tau,\; \text{nextTok})
$$

- $H$: `Heap` (mutable allocations).
- $S : \mathsf{BufPtr} \to \mathbb{Z}$ (`Semaphores`, counting semaphores addressed by element pointers, default $0$).
- $\tau : \mathsf{List}\;\mathsf{TraceEvent}$ (ghost trace log of `begin(namePtr, tok)` and `end_(tok)` events).
- $\text{nextTok} \in \mathbb{N}$ (fresh trace token counter).

Lexical environments $\rho : \mathsf{Var} \to \mathsf{Option}\;\mathsf{RuntimeVal}$ (`Env`) bind variables to tagged runtime values:

$$
v \in \mathsf{RuntimeVal} ::= \mathsf{int}(n) \mid \mathsf{buf}(b) \mid \mathsf{ptr}(p?) \mid \mathsf{task}(tid)
$$

with truthiness: $\mathsf{int}(n)$ is truthy iff $n \neq 0$, $\mathsf{ptr}(p?)$ is truthy iff $p? = \mathsf{some}\;p$, and bound $\mathsf{buf}$ / $\mathsf{task}$ values are always truthy (matching Slinky's `check(expr(b->sym()) != 0)`).

### 3.2 Expressions and Intrinsics ([`Slinky/Core/Expr.lean`](Slinky/Core/Expr.lean), [`Slinky/Semantics/ExprEval.lean`](Slinky/Semantics/ExprEval.lean))

`Expr` covers all 19 C++ `expr_node_type` variants (`var`, `bufField` for all 6 `BufferField`s, `const`, `constBuf`, `letE`, 13 `BinOp`s, `not`, `select`, `call`, and all 13 `Intrinsic`s).

Expression evaluation has signature:

$$
\mathrm{evalExpr}(F,\; \text{done},\; \rho,\; \sigma,\; e) \;\in\; \mathsf{Except}\;\mathsf{EvalError}\;(\mathsf{RuntimeVal} \times \mathsf{RuntimeState})
$$

where $F : \mathsf{ExprFnId} \to \mathsf{List}\;\mathbb{Z} \to \mathsf{Option}\;\mathbb{Z}$ interprets pure external expression callbacks and $\text{done} : \mathsf{TaskId} \to \mathbb{B}$ queries whether a concurrent task has completed (always `true` in sequential mode).

Notable evaluation rules:
- **Left-to-right threading**: Binary operators and `letE` bindings thread $\sigma$ strictly left-to-right.
- **Lazy branching & short-circuiting**:
  - `select` on $(c, t, f)$ evaluates only $t$ when $c$ is truthy and only $f$ otherwise.
  - `andThen` on $(e_1, \dots, e_k)$ stops and returns `0` at the first falsy argument (returning `1` if all are truthy).
  - `orElse` on $(e_1, \dots, e_k)$ stops and returns `1` at the first truthy argument (returning `0` if all are falsy).
- **Buffer inspection**: `bufField(b, f)` projects `rank`, `elemSize`, `min(d)`, `max(d)`, `stride(d)`, or `foldFactor(d)` (yielding `DimVal.broadcast` for $d \ge \mathrm{rank}(b)$). `bufferSizeBytes` computes $\text{elemSize} \cdot \prod_{d} (\text{if } d.\text{stride} = 0 \text{ then } 1 \text{ else } \mathrm{allocExtent}(d))$ (or $0$ if any $\mathrm{allocExtent}(d) = 0$). `validateBuffer` checks $\text{elemSize} \ge 0 \land \forall d,\; \mathrm{allocExtent}(d) \ge 0$.
- **Early deallocation** (`free(b)`): Marks $b$'s allocation as $\text{alive} := \text{false}$ in $H$, returning `1` (raising `EvalError.doubleFree` if already freed, `EvalError.readonlyBuffer` if constant, or succeeding as a no-op if `backing = none`).
- **Tracing** (`traceBegin(p)`, `traceEnd(tok)`): Appends `.begin p tok` / `.end_ tok` to $\sigma.\tau$ and returns the token / `1`.
- **Atomic counting semaphores**:
  - `semaphoreInit` on $(p, c?)$: Sets $S' = S[p \mapsto c]$ (default $c = 0$), returns `1`.
  - `semaphoreSignal` on $((p_1, c_1), \dots, (p_k, c_k))$: Atomically adds $c_i$ (default $1$) to each $S(p_i)$, returns `1`.
  - `semaphoreWait` on $((p_1, c_1), \dots, (p_k, c_k))$: **All-or-nothing atomic acquire** — if $\forall i,\; S(p_i) \ge c_i$, decrements every $S(p_i)$ by $c_i$ and returns `1`; otherwise fails with `EvalError.blocked` (leaving $S$ unchanged; in concurrent mode, this simply means the task cannot step yet).
- **Task barrier** (`waitFor` on $(t_1, \dots, t_k)$): Succeeds returning $k$ iff every task $t_i$ satisfies $\text{done}(t_i) = \text{true}$; otherwise returns `EvalError.blocked`.

**Pure expression evaluation** (`evalPureExpr`) runs `evalExpr` in an empty heap/state and succeeds only when the expression performs no heap, semaphore, or trace side effects.

> **Failure Outcomes vs. Evaluation Errors**: Throughout the semantics, we distinguish *recoverable runtime status codes* (`EvalOutcome.failed code σ`, such as a failed `check`, a callback returning a non-zero error code, or an invalid `allocate`/`make_buffer` size) from *ill-formed / stuck execution* (`EvalError`, such as unbound variables, out-of-bounds copy reads, double-frees, or blocked synchronization).

---

## 4. Input IR: Functional Graphs and `LoopNest` Schedules

### 4.1 Syntax ([`Slinky/Input/IR.lean`](Slinky/Input/IR.lean))

A pipeline specification (`PipelineSpec`, mirroring `slinky/builder/pipeline.h`) is a functional dataflow DAG paired with a detached loop schedule:

$$
\mathcal{P} = (\text{args},\; \text{inputs},\; \text{outputs},\; \text{buffers},\; \text{funcs},\; \text{lets},\; \mathcal{L},\; \text{options})
$$

- **`BufferExpr`**: Symbolic buffer node $(\text{sym}, \text{elemSize}, \text{dims}, \text{constant}?, \text{storage})$. External inputs and outputs may carry symbolic dimension constraints in `dims`; constant buffers carry an embedded `ConstBuffer`.
- **`Func`**: Purely functional computation node $(\text{id}, \text{kind}, \text{inputs}, \text{outputs})$ with:
  - `FuncInput`: $(\text{buffer}, \text{bounds} : \mathsf{BoxExpr}, \text{inputCrop}, \text{outputCrop}, \text{outputSlice})$. For a `call` func, `bounds` expresses the required input region as a function of the output dimension variables. For a `copy` func, `bounds` is a point map from unsliced output coordinates to source coordinates, while `inputCrop`/`outputCrop`/`outputSlice` support crops, padding, `makeConcat`, and `makeStack`.
  - `FuncOutput`: $(\text{buffer}, \text{dims} : \mathsf{List}\;\mathsf{Var})$ binding symbolic coordinate variables for the output buffer's axes.
  - `FuncKind`: Either `.call opId scalars attrs` (opaque user callback with `allowInPlace`, `minRank`, and `name` attributes) or `.copy copyOpId? isPadded` (built-in copy/pad/concat/stack).
- **`LoopNest` ($\mathcal{L}$)**: A detached tree of loops rooted at `root = 0`:
  - Each loop node $r \in \{1, \dots, |\mathcal{L}.\text{loops}|\}$ specifies $(\text{parent} < r,\; \text{dims} : \mathsf{List}\;(\text{buf} \times \text{dim}),\; \text{step},\; \text{maxWorkers})$, jointly tiling one or more output dimensions by `step`.
  - `placements : List (Var × LoopRef)` records explicit `place(buf, r)` compute scopes.
  - `stores : List (Var × LoopRef)` records explicit `store(buf, r)` allocation scopes.

### 4.2 Well-Formedness ([`Slinky/Input/WellFormed.lean`](Slinky/Input/WellFormed.lean))

A specification satisfies `PipelineSpec.WellFormed` when both the dataflow graph and the loop nest are structurally valid:

$$
\mathrm{WellFormed}(\mathcal{P}) \;\iff\; \mathrm{GraphWellFormed}(\mathcal{P}) \;\land\; \mathrm{LoopNestScheduleValid}(\mathcal{P}, \mathcal{P}.\text{loops}).
$$

- **`GraphWellFormed`**:
  - Buffer symbols and `FuncId`s are unique.
  - All pipeline inputs, pipeline outputs, and `Func` input/output edges reference declared buffers.
  - Every buffer has at most one producer `Func`; pipeline inputs and constant buffers have no producer; every other referenced buffer has a producer.
  - The producer-consumer dependency graph `FuncDep` is acyclic (witnessed by a strict topological ranking $\text{rank} : \mathsf{FuncId} \to \mathbb{N}$).
  - Copy funcs satisfy Slinky's structural invariants: exactly $1$ output, exactly $2$ inputs when `isPadded = true`, and every input bound is a point interval $[e, e]$.
- **`LoopNestScheduleValid`**:
  - `TreeWellFormed`: every loop node $i$ (at `LoopRef = i + 1`) satisfies $\text{parent} < i + 1$ (which implies every valid loop ref has `root = 0` as an ancestor — proved in `LoopNest.root_ancestor`), has non-empty `dims`, and all `placements` / `stores` refer to valid loop indices.
  - Every `(buf, dim)` in a loop references a produced buffer and one of its output dimension symbols.
  - All loops tiling outputs of a single `Func` lie along one root-to-leaf chain (pairwise comparable under `LoopNest.Ancestor`).
  - Any explicit `place(buf, r)` lies at or inside every loop tiling `buf`'s producer `Func`.

### 4.3 Schedule-Independent Functional Semantics ([`Slinky/Input/Semantics.lean`](Slinky/Input/Semantics.lean))

In the Input IR, buffers denote pure mathematical arrays (`MathBuf`):

$$
M = (\text{rank},\; \text{elemSize},\; \vec{d},\; \text{data} : \mathsf{Coord} \to \mathsf{Option}\;\mathbb{Z})
$$

with no pointers, strides, or storage folding.

Opaque `call` operations denote pure mathematical functions (`OpSpec`):

$$
\mathcal{F} : \mathsf{List}\;\mathbb{Z} \to \mathsf{List}\;\mathsf{MathBuf} \to \mathbb{N} \to \mathsf{Coord} \to \mathsf{Option}\;\mathbb{Z}
$$

subject to two semantic contracts used by Slinky's compiler passes:

1. **Bounds locality (`RespectsBounds`)**: For every output $o_j$ of func $f$ and every coordinate $\vec{c}$, the value $\mathcal{F}(\vec{s}, \vec{M}, j, \vec{c})$ depends *only* on the entries of each input $M_i$ within the required box $B_i(\vec{c}) = [\![ \text{inp}_i.\text{bounds} ]\!]_{\rho[o_j.\text{dims} \mapsto \vec{c}]}$:

   $$
   \big(\forall i,\; M_i \equiv_{B_i(\vec{c})} M'_i\big) \;\implies\; \mathcal{F}(\vec{s}, \vec{M}, j, \vec{c}) = \mathcal{F}(\vec{s}, \vec{M}', j, \vec{c}).
   $$

2. **Shift invariance (`ShiftInvariantAbove`)**: When `attrs.minRank = some r`, the output value at $\vec{c}$ depends only on coordinates $c_0, \dots, c_{r-1}$ (justifying `remove_pure_dims`).

Copy funcs (`FuncKind.copy`) have direct mathematical semantics (`evalCopyFuncAt`): for an output coordinate $\vec{c}$, an input edge applies only if $\vec{c}$ matches its `outputSlice` and lies in its `outputCrop`; its unsliced coordinates map via `inp.bounds` to source coordinate $\vec{c}_{\text{src}}$; if $\vec{c}_{\text{src}}$ lies in `inputCrop` and inside the source buffer's domain, it yields $M_{\text{src}}(\vec{c}_{\text{src}})$, else for padded copies it falls back to $M_{\text{pad}}(\vec{c})$. Multi-input unpadded copies (`makeConcat`, `makeStack`) fold edges in order.

#### Whole-Graph Denotation (`EvalFuncGraph`)

Given an operation environment `opEnv`, scalar arguments $\vec{a}$, external input metadata and mathematical buffers $(\vec{B}_{\text{in}}, \vec{M}_{\text{in}})$, and external output metadata and mathematical buffers $(\vec{B}_{\text{out}}, \vec{M}_{\text{out}})$, we write

$$
\mathrm{EvalFuncGraph}(\text{opEnv}, \mathcal{P}, \vec{a}, \vec{B}_{\text{in}}, \vec{M}_{\text{in}}, \vec{B}_{\text{out}}, \vec{M}_{\text{out}})
$$

iff there exist a top-level pure environment $\rho = \mathrm{buildSpecEnv}(\mathcal{P}, \vec{a}, \vec{B}_{\text{in}}, \vec{B}_{\text{out}})$ and a buffer valuation $\mu : \mathsf{Var} \to \mathsf{Option}\;\mathsf{MathBuf}$ such that:
1. Every external input $v_i$ maps to $M_{\text{in}, i}$.
2. Every constant buffer $b$ with payload $cb$ maps to $\mathrm{MathBuf.ofConst}(cb)$.
3. Every `Func` $f \in \mathcal{P}.\text{funcs}$ satisfies its defining equation (`FuncSatisfied`):
   - For `.call opId scalarExprs _`: $\forall j, \vec{c},\; \mu(o_j.\text{buffer}).\text{data}(\vec{c}) = \mathcal{F}_{\text{opId}}([\![ \text{scalarExprs} ]\!]_\rho, \mu(\vec{\text{in}}), j, \vec{c})$.
   - For `.copy _ isPadded`: $\forall \vec{c},\; \mu(o.\text{buffer}).\text{data}(\vec{c}) = \mathrm{evalCopyFuncAt}(\rho, \text{isPadded}, \vec{\text{in}}, o, \vec{c})$.
4. Every external output $v_j$ agrees with $M_{\text{out}, j}$ at all coordinates inside $B_{\text{out}, j}$'s domain (`MathBuf.AgreeOnDomain`).

Because $\mathcal{P}.\text{loops}$ does not appear anywhere in `EvalFuncGraph`, schedule independence is an immediate definitional theorem (`evalFuncGraph_schedule_independent`):

$$
\forall \mathcal{L}',\quad \mathrm{EvalFuncGraph}(\text{opEnv}, \mathcal{P}[\text{loops} \mapsto \mathcal{L}'], \dots) \;\iff\; \mathrm{EvalFuncGraph}(\text{opEnv}, \mathcal{P}, \dots).
$$

For executable testing on topologically sorted graphs, `evalFuncGraphOrdered` computes the output `MathBuf`s constructively.

---

## 5. Output IR: Imperative Pipelines

### 5.1 Syntax ([`Slinky/Output/IR.lean`](Slinky/Output/IR.lean))

A compiled pipeline (`Pipeline`) binds top-level scalar arguments, input buffers, and output buffers around a statement body (`Stmt`), which covers all 15 C++ `stmt_node_type` constructors plus `nop`:

- **Primitives**: `nop`, `callStmt(opId, inSyms, outSyms, scalars, attrs)`, `copyStmt(copyOpId?, src, srcX, dst, dstX, pad?)`, `check(cond)`.
- **Control flow & scoping**: `block(stmts)`, `letStmt(lets, body, isClosure, isConstant, maxSym?)`, `loop(sym, maxWorkers, bounds, step?, body)`, `async(sym?, task, body)`.
- **Allocation & buffer views**: `allocate(sym, storage, elemSize, dims, body)`, `makeBuffer(sym, base?, elemSize?, dims, body)`, `cloneBuffer(sym, src, body)`, `cropBuffer(sym, src, bounds, body)`, `cropDim(sym, src, dim, bounds, body)`, `sliceBuffer(sym, src, atCoords, body)`, `sliceDim(sym, src, dim, atCoord, body)`, `transpose(sym, src, dims, body)`.

### 5.2 Sequential Big-Step Semantics ([`Slinky/Output/Semantics.lean`](Slinky/Output/Semantics.lean))

Statements evaluate to an `EvalOutcome`, either normal completion $\mathsf{ok}(\sigma')$ (status code $0$) or early termination $\mathsf{failed}(c, \sigma')$ with non-zero status code $c$. We write $\rho, \sigma \vdash s \Downarrow \omega$ for `EvalStmt rtEnv ρ σ s ω`.

Selected core rules:

$$
\frac{}{\rho, \sigma \vdash \mathsf{nop} \Downarrow \mathsf{ok}(\sigma)} \quad (\mathsf{Nop})
$$

$$
\frac{\rho(\vec{x}_{\text{in}}) = \vec{b}_{\text{in}} \quad \rho(\vec{x}_{\text{out}}) = \vec{b}_{\text{out}} \quad \rho, \sigma \vdash \vec{e}_s \Downarrow (\vec{s}, \sigma_1) \quad \text{cb}(\vec{b}_{\text{in}}, \vec{b}_{\text{out}}, \vec{s}, \sigma_1.H) = \mathsf{ok}(H')}{\rho, \sigma \vdash \mathsf{callStmt}(\text{op}, \vec{x}_{\text{in}}, \vec{x}_{\text{out}}, \vec{e}_s) \Downarrow \mathsf{ok}(\sigma_1[H \mapsto H'])} \quad (\mathsf{Call\text{-}Ok})
$$

(If $\text{cb}$ returns $\mathsf{error}(c)$ with $c \neq 0$, `callStmt` yields $\mathsf{failed}(c, \sigma_1)$.)

$$
\frac{\rho, \sigma \vdash e_{\text{cond}} \Downarrow (v, \sigma_1) \quad \mathrm{isTruthy}(v) = \text{true}}{\rho, \sigma \vdash \mathsf{check}(e_{\text{cond}}) \Downarrow \mathsf{ok}(\sigma_1)}
\qquad
\frac{\rho, \sigma \vdash e_{\text{cond}} \Downarrow (v, \sigma_1) \quad \mathrm{isTruthy}(v) = \text{false}}{\rho, \sigma \vdash \mathsf{check}(e_{\text{cond}}) \Downarrow \mathsf{failed}(1, \sigma_1)}
$$

#### Loops and Tiling Coverage

Loop iteration enumeration (`loopIters`, matching `eval_loop_serial` in `evaluate.cc`) produces:

$$
\mathrm{loopIters}([a, b], \text{step}) = \begin{cases}
  \mathsf{none} & \text{if } \text{step} = 0 \\
  \mathsf{some}\;\big[\,a + k \cdot \text{step} \;\big|\; 0 \le k \le \lfloor (b - a) / \text{step} \rfloor\,\big] & \text{if } \text{step} > 0 \land a \le b \\
  \mathsf{some}\;[\,] & \text{if } \text{step} > 0 \land a > b \\
  \mathsf{some}\;[a] & \text{if } \text{step} < 0
\end{cases}
$$

For any $\text{step} > 0$ and $x \in [a, b]$, `loopIters_covers_interval` proves there exists an iteration $i \in \mathrm{loopIters}([a, b], \text{step})$ whose tile $[i, i + \text{step} - 1]$ covers $x$. `EvalLoopIters` executes iterations sequentially in order, short-circuiting immediately on the first `.failed c σ'`.

#### Scoped Allocation and Early-Free Safety

$$
\frac{\begin{array}{c}
  \rho, \sigma \vdash e_{\text{sz}} \Downarrow (\text{sz}, \sigma_1) \quad \rho, \sigma_1 \vdash \vec{D} \Downarrow (\vec{d}_{\text{raw}}, \sigma_2) \quad \text{sz} \ge 0 \quad \forall d \in \vec{d},\; \mathrm{allocExtent}(d) \ge 0 \\
  \mathrm{alloc}(\sigma_2.H, \vec{d}, \text{sz}, \text{storage}) = (id, b, H_a) \quad \rho[x \mapsto \mathsf{buf}(b)],\, \sigma_2[H \mapsto H_a] \vdash s \Downarrow \omega
\end{array}}{\rho, \sigma \vdash \mathsf{allocate}(x, \text{storage}, e_{\text{sz}}, \vec{D}, s) \Downarrow \mathrm{freeOnExit}(id, \omega)} \quad (\mathsf{Alloc\text{-}Ok})
$$

where $\vec{d} = \mathrm{dropTrailingBroadcasts}(\vec{d}_{\text{raw}})$ and $\mathrm{freeOnExit}(id, \omega)$ calls `Heap.freeIfAlive id` on $\omega$'s final heap regardless of whether $\omega$ is `.ok` or `.failed`. Using `freeIfAlive` ensures allocations freed early by `insert_early_free` (`free(x)`) are not double-freed upon scope exit, while allocations whose bodies unwind on error are still cleaned up. If $\text{sz} < 0$ or any $\mathrm{allocExtent}(d) < 0$, `allocate` returns $\mathsf{failed}(-1, \sigma_2)$.

#### Scoped Buffer Views, Closures, `copyStmt`, and `async`

- **Buffer views** (`cloneBuffer`, `cropBuffer`, `cropDim`, `sliceBuffer`, `sliceDim`, `transpose`, `makeBuffer`) evaluate their bound/coordinate expressions, construct the derived `BufferVal` descriptor, execute `body` with `sym` bound to the new view, and restore the outer lexical environment on exit.
- **Let bindings** (`letStmt`): Evaluates `lets` left-to-right into $\rho_1$. When `isClosure = true`, restricts $\rho_1$ to only the bound variables in `lets` (`applyLetEnv`), enforcing closure capture discipline even in sequential execution.
- **Direct `copyStmt`** (`execCopyStmt`): No-op if `dst` is empty or null. Otherwise, for each coordinate $\vec{c} \in \mathrm{allCoords}(\text{dst}.\text{domain})$, evaluates $\vec{c}_{\text{src}} = [\![ \text{srcX} ]\!]_{\rho[\text{dstX} \mapsto \vec{c}]}$; if `src` is non-null and contains $\vec{c}_{\text{src}}$, writes $\mathrm{readBuf}(H, \text{src}, \vec{c}_{\text{src}})$ to $\text{dst}[\vec{c}]$; otherwise, if `pad?` is present, writes $\mathrm{readBuf}(H, \text{pad}, \vec{c})$ to $\text{dst}[\vec{c}]$.
- **Sequential `async`**: Evaluates `task` to $\omega_{\text{task}}$, then evaluates `body` in $\omega_{\text{task}}$'s state (binding `sym?` to task `0`), returning the task's failure code if `task` failed and `body`'s outcome otherwise (matching `evaluate.cc` when no thread pool is attached).
- **Executable interpreter**: `execStmt` / `execPipeline` mirror `EvalStmt` / `EvalPipeline` with a fuel parameter for running concrete pipelines in `lake test`.

### 5.3 Concurrent Small-Step Semantics ([`Slinky/Output/Concurrent.lean`](Slinky/Output/Concurrent.lean))

To reason about Slinky's parallel execution (`maxWorkers > 1`), `async`/`wait_for`, and semaphore synchronization, we define a non-deterministic small-step interleaving machine over configurations (`ConcState`):

$$
\Sigma = (T,\; \sigma)
$$

where $\sigma$ is the shared `RuntimeState` and $T : \mathsf{List}\;\mathsf{TaskStatus}$ is the pool of tasks indexed by `TaskId`:

$$
\text{status} ::= \mathsf{running}(s, \rho, K) \;\mid\; \mathsf{returnOk}(K) \;\mid\; \mathsf{unwindFail}(c, K) \;\mid\; \mathsf{done}(c)
$$

Each task carries an explicit continuation stack $K$ of frames (`KontFrame`):
- `seq(rest, ρ)` — remaining statements in a `block`
- `restoreEnv(ρ_saved)` — lexical scope exit
- `freeOnExit(id, ρ_saved)` — allocation scope exit (frees even during `unwindFail`)
- `loopNext(sym, restIters, body, ρ_saved)` — remaining iterations of a serial loop
- `joinLoop(childTids, ρ_saved)` — parallel loop barrier waiting on all worker tasks
- `joinAsync(childTid, ρ_saved)` — async scope barrier waiting on the spawned child task

#### Key Concurrent Transitions (`ConcStep`)

At each step $\Sigma \longrightarrow \Sigma'$, the machine non-deterministically selects *any* task `tid` with an enabled transition:

1. **Parallel loop spawning** (`step_loop_parallel`): When $\text{mw} > 1$ and $|\text{iters}| > 1$:
   - Initializes the worker template via `initWorkerTask(ρ, body, some sym)`: if `body` is a closure `letStmt`, unwraps its inner body and restricts `ρ` to the captured variables excluding `sym` (matching `init_context` in `evaluate.cc`).
   - Appends one `.running workerBody (baseEnv[sym ↦ i]) []` task per $i \in \text{iters}$ with fresh IDs `childIds`.
   - Transitions parent `tid` to `.returnOk (.joinLoop childIds ρ :: K)`.
2. **Parallel loop join** (`ret_joinLoop` / `fail_joinLoop`): Enabled *only* when every task in `childIds` is `.done _`. Propagates the first non-zero worker failure code (`firstFailureCode`) or resumes `.returnOk K` if all succeeded.
3. **Async spawning & join** (`step_async`, `ret_joinAsync`, `fail_joinAsync`): Spawns `task` as a fresh child task `childId` (using `initWorkerTask`), optionally binds `sym ↦ .task childId` in the parent, pushes `.joinAsync childId ρ`, and runs `body` concurrently with the child. On exit, the parent blocks at `joinAsync` until `childId` reaches `.done c`.
4. **Blocking synchronization**: Because `evalExpr` returns `EvalError.blocked` when `semaphoreWait` cannot atomically satisfy all $(p_i, c_i)$ counts or when `waitFor` sees an unfinished task, `step_check_pass`/`step_check_fail` are simply *not enabled* for that task until another concurrent task executes `semaphoreSignal` or finishes.
5. **Failure unwinding**: An `.unwindFail c K` task discards `seq`, `restoreEnv`, and `loopNext` frames, still frees allocations on `freeOnExit`, and still joins children on `joinLoop`/`joinAsync` before reaching `.done c`.

Multi-step execution is the reflexive-transitive closure `ConcSteps := Relation.ReflTransGen (ConcStep rtEnv)`. `ConcEvalPipeline` relates an initial pipeline state to an outcome $\omega$ whenever there exists a trace $\Sigma_0 \longrightarrow^* \Sigma_{\text{end}}$ where root task `0` and all spawned tasks have reached `.done _`.

---

## 6. Correctness Contracts for `build_pipeline` ([`Slinky/Correctness.lean`](Slinky/Correctness.lean))

### 6.1 Bridging Imperative Heaps to Functional Buffers

Any runtime buffer $b$ in heap $H$ is observed as a pure functional `MathBuf` via:

$$
\mathrm{readMathBuf}(H, b) = \big(\mathrm{rank}(b),\; b.\text{elemSize},\; b.\text{dims},\; \lambda \vec{c}.\; \mathrm{readBuf}(H, b, \vec{c})\big).
$$

A runtime environment `rtEnv` **refines** a functional specification environment `opEnv` on `spec` (`RuntimeOpEnv.Refines`) when they share pure expression callbacks and, for every `.call opId scalarExprs attrs` func $f$:
1. **`CallbackMatchesSpec`**: Whenever `cb` succeeds on `(inBufs, outBufs, scalars, H)` producing $H'$:
   - Every coordinate $\vec{c}$ inside each non-null, non-empty output crop `outBufs[j]` receives `opSpec scalars (inBufs.map (readMathBuf H)) j c`.
   - Every cell in an output allocation *outside* the cropped written region (`¬ CellInWrittenRegion`) is unchanged (and metadata/liveness are preserved).
   - Every allocation not backing `outBufs` is completely untouched (`Heap.SameOutside`).
2. **`CallbackTotalOnValid`**: Whenever arguments satisfy `ValidCallArgs` (live allocations, non-self-aliased outputs, disjoint output allocations, and input-output aliasing only when permitted by `attrs.allowInPlace`) and `opSpec` is defined on all output coordinates, `cb` succeeds.
3. `opSpec` satisfies `RespectsBounds` (and `ShiftInvariantAbove` when `attrs.minRank` is set).

### 6.2 Output Equivalence and Heap Framing

- **`OutputsMatchFunctional`**: Observing `outBufs` in final heap $H_1$ matches `EvalFuncGraph` on `inBufs` observed in initial heap $H_0$:

  $$
  \mathrm{EvalFuncGraph}\big(\text{opEnv}, \mathcal{P}, \vec{a}, \vec{b}_{\text{in}}, \mathrm{readMathBuf}(H_0, \vec{b}_{\text{in}}), \vec{b}_{\text{out}}, \mathrm{readMathBuf}(H_1, \vec{b}_{\text{out}})\big).
  $$

- **`HeapFrame`**: Every allocation in $H_0$ outside `outBufs` is unchanged in $H_1$, and output allocations remain live with unchanged metadata and untouched cells outside their requested domains.

### 6.3 Top-Level Compiler Specifications

For any candidate compiler $\texttt{build} : \texttt{PipelineSpec} \to \mathsf{Except}\;\texttt{BuildError}\;\texttt{Pipeline}$:

1. **Sequential Soundness (`BuildPipelineSound`)**: For every well-formed `spec` compiled to `pipe`, every refining `(opEnv, rtEnv)`, valid external inputs, and succeeding sequential run $\mathrm{EvalPipeline}(\text{rtEnv}, \text{pipe}, \vec{a}, \vec{b}_{\text{in}}, \vec{b}_{\text{out}}, \sigma_0, \mathsf{ok}(\sigma_1))$:

   $$
   \mathrm{OutputsMatchFunctional}(\dots, \sigma_0.H, \sigma_1.H) \;\land\; \mathrm{HeapFrame}(\vec{b}_{\text{out}}, \sigma_0.H, \sigma_1.H).
   $$

2. **Sequential Completeness / Progress (`BuildPipelineComplete`)**: Under the same hypotheses plus `FunctionalInputsSufficient` (caller inputs cover a concrete required-box closure `reqBox` under declared `FuncInput.bounds` interval arithmetic `evalFuncInputBounds`, all loop steps evaluate to $> 0$, all pure expressions evaluate cleanly, and the functional graph is total across `reqBox`), there *exists* a succeeding execution $\sigma_1$ satisfying `EvalPipeline ... (ok σ₁)`, `OutputsMatchFunctional`, and `HeapFrame` (guaranteeing no spurious check failures or runtime errors).
3. **Concurrent Soundness (`BuildPipelineConcSound`)**: Every terminating concurrent interleaving $\mathrm{ConcEvalPipeline}(\text{rtEnv}, \text{pipe}, \dots, \mathsf{ok}(\sigma_1))$ produces outputs matching `EvalFuncGraph` and satisfies `HeapFrame`.

---

## 7. Verified `buildPipeline` Compiler ([`Slinky/Builder/`](Slinky/Builder/))

A formally verified DAG-based compiler `Slinky.Builder.buildPipeline : PipelineSpec → Except BuildError Pipeline` lowers functional Input IR graphs directly to imperative Output IR `Pipeline`s in five modular stages:

1. **Stage 1 — Schedule & DAG Resolution ([`Resolve.lean`](Slinky/Builder/Resolve.lean))**: Validates graph acyclicity, unique buffer/func/arg/let symbols, `LoopNest` tree well-formedness, and detached scheduling invariants; computes reverse-topological producer-before-consumer ordering, per-func `computeAt`, per-buffer `storeAt`, per-scope ordered `scopeItems`, and `loopCrops` (`resolveSchedule_valid : ResolvedValid`).
2. **Stage 2 — Expression Sanitization & Symbolic Bounds Propagation ([`Fresh.lean`](Slinky/Builder/Fresh.lean), [`Sanitize.lean`](Slinky/Builder/Sanitize.lean), [`Bounds.lean`](Slinky/Builder/Bounds.lean), [`Analyze.lean`](Slinky/Builder/Analyze.lean))**:
   - Captures external buffer metadata (`bufMin`, `bufMax`, `bufStride`, `bufFoldFactor`, `bufElemSize`, `bufRank`) into fresh root scalar bindings so downstream bounds expressions remain invariant under nested `cropDim`/`cropBuffer` shadowing.
   - Hoists call scalar arguments to root bindings.
   - Propagates symbolic interval bounds backward over the DAG at root and per loop scope, intersecting tiled dimensions with `[loopVar, loopVar + step - 1]` and deriving tight `loopBounds` covering all tiled consumers (`analyzePipeline_valid : AnalyzedValid`, `analyze_mono_reqBox`).
3. **Stage 3a — DAG Sliding-Window & Ring-Buffer Storage Folding ([`Affine.lean`](Slinky/Builder/Affine.lean), [`SlideFold.lean`](Slinky/Builder/SlideFold.lean))**:
   - **Affine & Monotonicity Analysis (`Affine.lean`)**: Extracts affine coefficients $(a, b)$ with respect to a loop variable, proves monotonic non-decreasingness (`isMonoNonDec`), computes sound static extent upper bounds (`constExtentUpperBound`), checks disjointness across adjacent tiles (`proveDisjoint`), finds exact warmup shifts for constant steps (`findWarmupShift`), and strips empty-guard wrappers safely (`stripEmptyGuardReq`).
   - **Per-Loop Sliding & Folding (`SlideFold.lean`)**: Walks loops in parent-before-child order, refining per-loop production bounds (`curBounds`) alongside full consumer-required bounds (`rawBounds`). For disjoint tiles, folds non-escaping internal buffers to their constant tile width; for monotonically overlapping windows (such as 2D stencils), tightens producer bounds to $\max(\text{rawLo}, \text{prevHi} + 1)$ (either via warmup-shifted `loopBounds` for static constant steps or via a fresh `origMinVar` `letStmt` + `select` fallback for symbolic steps) and computes sound ring-buffer `foldFactor`s while skipping zero-`elemSize`, multi-output-coupled, or escaping buffers. Also validates explicit user-provided constant `foldFactor`s on internal buffers (widening when $\ge$ required extent, rejecting with `BuildError.unsupportedFeature` otherwise). Certified by `slideAndFold_valid : FoldedValid` and `slideAndFold_mono_reqBox`.
4. **Stage 3b — DAG Copy Aliasing ([`Alias.lean`](Slinky/Builder/Alias.lean))**:
   - Eliminates redundant copies and intermediate allocations directly on the DAG (mirroring DAG-level `alias_copies_dag`), building an acyclic `AliasForest` of parent links and `AliasTransform`s across four emitted view kinds: `.cropOnly` (identity/crop), `.sliceView` (backward `makeStack`), `.transposeView` (bijective axis permutation), and `.shiftedMakeBuffer` (affine pointer-offset `.makeBuffer` with `.bufferAt` and inherited ring-buffer folding).
   - Supports both forward and backward aliasing (including backward aliasing into external outputs and multi-input `makeConcat`/`makeStack` with disjointness verification via `copyEdgesDisjoint_sound`), forward padded copy aliasing with internal root growth (`wasGrown`, fresh `sharedSym`, grown `physBounds`), and read-only forward aliasing of folded parents when consumers do not escape the fold loop (skipped when `options.noAliasBuffers = true`). Certified by `aliasCopies_valid : AliasedValid`.
5. **Stage 4 — Direct Emission & Post-Emission Optimization ([`Emit.lean`](Slinky/Builder/Emit.lean), [`InPlace.lean`](Slinky/Builder/InPlace.lean), [`LowerCopy.lean`](Slinky/Builder/LowerCopy.lean))**:
   - **Direct Emission (`Emit.lean`)**: Emits structural buffer checks, top-level `spec.lets`, external buffer constraint checks, sanitizer replacements, hoisted scalars, constant buffer bindings, input-sufficiency checks, external-output copy coverage checks, alias crop-endpoint checks, external-output alias clones, and recursive `makeLoop` scopes with alias-depth-ordered declarations (root `allocate` + optional grown `cropBuffer`, or aliased `cloneBuffer`/`cropBuffer`/`sliceBuffer`/`transpose`/`makeBuffer` views), `.uncropped` clones, optional symbolic-step `origMinVar` `letStmt`s, warmup-shifted `loop`s, `cropDim`/`cropBuffer`, and `callStmt`/non-eliminated `copyStmt` (with `emitRawPipeline` certified pure-sequential via `stmtIsPureSeq`).
   - **In-Place Buffer Reuse (`InPlace.lean`)**: Post-emission fixed-point pass `aliasInPlace` (skipped when `options.noAliasBuffers = true`) rewrites eligible same-scope `allocate B` into `cloneBuffer B A` or `cropBuffer B A` when a `callStmt` permits in-place reuse (`CallAttrs.allowsInPlace`) and `A` (plus all its aliases) is dead after the call, supporting multi-stage chains `A → B → C`. Certified via a 2-phase injective `AllocId`-renaming bisimulation (`aliasInPlace_sound_to_spec`, `aliasInPlace_complete`).
   - **Copy Lowering (`LowerCopy.lean`)**: Post-emission pass `implementCopies` lowers every non-pass-through `copyStmt` dimension into explicit `cloneBuffer` + serial `loop` + `sliceDim` nests in `Box.allCoords` order, leaving only canonical primitive `copyStmt`s (`IsPrimitiveCopyStmt`). Certified via bidirectional `EvalStmt` equivalence (`implementCopies_sound`, `implementCopies_complete`, `implementCopies_primitive`).

### End-to-End Mechanized Theorems ([`Soundness.lean`](Slinky/Builder/Soundness.lean), [`ViewLemmas.lean`](Slinky/Builder/ViewLemmas.lean))

Both top-level sequential contracts from Section 6.3 are proved unconditionally with zero `sorry` and standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`), covering the full Stage 1–4 pipeline (folded ring buffers, sliding windows, DAG copy aliasing with root growth and folded-parent aliasing, post-emission `aliasInPlace`, and `implementCopies`):

- **`Slinky.Builder.buildPipeline_sound : BuildPipelineSound buildPipeline`**: Every succeeding execution of a compiled pipeline matches `EvalFuncGraph` and satisfies `HeapFrame`.
- **`Slinky.Builder.buildPipeline_complete : BuildPipelineComplete buildPipeline`**: Under `ExternalInputsValid` and `FunctionalInputsSufficient`, every compiled pipeline executes cleanly to `.ok st₁` matching `EvalFuncGraph` and `HeapFrame`.

---

## 8. Worked Examples, Tests, and Verified Theorems

Five example and test modules validate the semantics and end-to-end verified compiler (all proved with zero `sorry` and standard Lean axioms only):

| Example | File | What It Demonstrates & Proves |
| --- | --- | --- |
| **1D Tiled Elementwise** | [`Slinky/Examples/Elementwise.lean`](Slinky/Examples/Elementwise.lean) | `mul2 → add1` tiled via `LoopNest`. Theorem `elementwise_tiled_refines` proves full refinement (`OutputsMatchFunctional`) universally over arbitrary bounds $[lo, hi]$, arbitrary tile size $\text{step} > 0$, arbitrary pure functions $f, g$, and arbitrary refining callbacks. |
| **2D Sliding-Window Stencil** | [`Slinky/Examples/StencilFold.lean`](Slinky/Examples/StencilFold.lean) | `add1 → sum3x3` scheduled with `LoopNest` (`store(intm, root)`) and lowered with 2 warmup iterations and `foldFactor = 3`. Theorem `stencil_fold3_distinct_slots` proves pairwise non-interference of any 3-row window $[y-1, y+1]$ under `foldCoord`. |
| **Copy & View Operations** | [`Slinky/Examples/CopyOps.lean`](Slinky/Examples/CopyOps.lean) | Executable tests covering padded `copyStmt`, `makeConcat` (`cropDim` + `copyStmt`), `makeStack` (`sliceDim` + `copyStmt`), and 2D `transpose` + `copyStmt`. |
| **Concurrent Execution** | [`Slinky/Examples/Concurrent.lean`](Slinky/Examples/Concurrent.lean) | Mechanized `ConcSteps` derivations: `parallel_loop_out_of_order_trace` (parallel loop with closure where worker 1 completes before worker 0) and `async_semaphore_handoff_trace` (`async` producer writing a buffer and calling `semaphore_signal`, unblocking a consumer calling `semaphore_wait`, copying to output, and calling `wait_for`). |
| **Verified `buildPipeline` Tests** | [`Slinky/Examples/BuildPipelineTests.lean`](Slinky/Examples/BuildPipelineTests.lean) | End-to-end executable tests compiling 1D tiled elementwise, 2D stencil (verifying emitted `foldFactor = 3` and warmup shift `min - 2`), disjoint-tile folding (`store(tmp, root)`), multi-output and coupled-dim sliding guards, zero-`elemSize` non-folding, symbolic-step sliding (`origMinVar` `letStmt` + `select` fallback), explicit user `foldFactor` acceptance/rejection, DAG copy aliasing (forward identity, backward to external output, shifted `makeBuffer` + `bufferAt`, 2D transpose, `makeConcat`/`makeStack` internal backward aliasing, forward padded alias with root growth, folded-parent forward aliasing & escape rejection), post-emission `aliasInPlace` (single, 2-call chain, live-after-use rejection), `implementCopies` (strided & coupled padded copy lowering to primitive loops), diamond DAGs, external/internal padded copies, `makeConcat`, `makeStack`, constant buffers + `lets` + metadata + call scalars, and 2D nested tiled `LoopNest`s via `buildPipeline` and checking cell-by-cell agreement against `evalFuncGraphOrdered`, plus negative rejection tests. |

---

## 9. Module Map

| Directory / File | Contents |
| --- | --- |
| [`Slinky.lean`](Slinky.lean) | Root library re-exporting all modules |
| [`TestMain.lean`](TestMain.lean) | Executable test driver (`lake test`) |
| [`scripts/check_axioms.lean`](scripts/check_axioms.lean) | Programmatic axiom audit checking every `Slinky.*` declaration |
| [`Slinky/Core/Var.lean`](Slinky/Core/Var.lean) | Typed IDs (`Var`, `FuncId`, `OpId`, `CopyOpId`, `ExprFnId`, `AllocId`, `TaskId`), `Coord`, `Val` |
| [`Slinky/Core/Arithmetic.lean`](Slinky/Core/Arithmetic.lean) | `slinkyDiv`, `slinkyMod`, `floorDiv`, `ceilDiv`, `alignUp`, `alignDown`, ring-buffer injectivity |
| [`Slinky/Core/Interval.lean`](Slinky/Core/Interval.lean) | `Interval`, `Box`, enumeration (`elements`, `allCoords`), intersection & hull |
| [`Slinky/Core/Buffer.lean`](Slinky/Core/Buffer.lean) | `DimVal`, `foldCoord`, `AxisExpr`, `CoordMap`, `ConstBuffer`, `BufferVal`, view ops |
| [`Slinky/Core/Expr.lean`](Slinky/Core/Expr.lean) | `BufferField`, `BinOp`, `Intrinsic`, `Expr`, `IntervalExpr`, `BoxExpr`, `DimExpr` |
| [`Slinky/Semantics/Memory.lean`](Slinky/Semantics/Memory.lean) | `Alloc`, `Heap`, `SameOutside`, `RuntimeVal`, `Env`, `Semaphores`, `TraceEvent`, `RuntimeState` |
| [`Slinky/Semantics/ExprEval.lean`](Slinky/Semantics/ExprEval.lean) | `EvalError`, total `evalExpr`, `evalPureExpr`, `evalPureInt`, `evalPureBox` |
| [`Slinky/Input/IR.lean`](Slinky/Input/IR.lean) | `BufferExpr`, `CallAttrs`, `FuncInput`, `FuncOutput`, `FuncKind`, `Func`, `LoopNest`, `PipelineSpec` |
| [`Slinky/Input/WellFormed.lean`](Slinky/Input/WellFormed.lean) | `LoopNest.TreeWellFormed`, `Ancestor`, `GraphWellFormed`, `LoopNestScheduleValid`, `WellFormed` |
| [`Slinky/Input/Semantics.lean`](Slinky/Input/Semantics.lean) | `MathBuf`, `OpSpec`, `RespectsBounds`, `evalCopyFuncAt`, `EvalFuncGraph`, `evalFuncGraph_schedule_independent` |
| [`Slinky/Output/IR.lean`](Slinky/Output/IR.lean) | `Stmt` (all 16 constructors), `Pipeline` |
| [`Slinky/Output/Semantics.lean`](Slinky/Output/Semantics.lean) | `EvalOutcome`, `loopIters`, `execCopyStmt`, `EvalStmt`, `EvalPipeline`, `execStmt`, `execPipeline` |
| [`Slinky/Output/Concurrent.lean`](Slinky/Output/Concurrent.lean) | `KontFrame`, `TaskStatus`, `ConcState`, `initWorkerTask`, `ConcStep`, `ConcSteps`, `ConcEvalPipeline` |
| [`Slinky/Correctness.lean`](Slinky/Correctness.lean) | `readMathBuf`, `RuntimeOpEnv.Refines`, `HeapFrame`, `BuildPipelineSound`, `BuildPipelineComplete`, `BuildPipelineConcSound` |
| [`Slinky/Builder/`](Slinky/Builder/) | `Fresh.lean`, `Sanitize.lean`, `Bounds.lean`, `Resolve.lean`, `Analyze.lean`, `Affine.lean`, `SlideFold.lean`, `Alias.lean`, `LowerCopy.lean`, `InPlace.lean`, `Emit.lean`, `ViewLemmas.lean`, `Soundness.lean` (`buildPipeline`, `buildPipeline_sound`, `buildPipeline_complete`) |
| [`Slinky/Examples/`](Slinky/Examples/) | `Elementwise.lean`, `StencilFold.lean`, `CopyOps.lean`, `Concurrent.lean`, `BuildPipelineTests.lean` |
