# Upstream Bytecode Alliance / Wasmtime / Cranelift Contribution Package

**Upstream base:** `bytecodealliance/wasmtime` `main` @ `e7238f7` (Cranelift `0.139.0-dev`)  
**Local clone & branch:** `/home/dev/work/wasmtime-cranelift-pr` — branch `x64-extmul-elide-splat-pshufd` (commit `9a34124`)  
**Patch file:** `/home/dev/work/wasmtime-cranelift-pr/0001-x64-elide-redundant-pshufd-on-splat-operands-in-i64x.patch`  
**Standalone `.wat` reproducer & benchmark:** `/home/dev/.gemini/antigravity-cli/brain/abf3d6da-7365-4837-970d-38b2b35e3722/scratch/bigint_extmul_bench.wat`

---

## 0. Triage of the Two Investigated Items

| # | Item | Upstream Status (`e7238f7`) | Action |
|---|------|-----------------------------|--------|
| **1** | `i64x2.extmul_{low,high}_i32x4_{s,u}` unconditional `pshufd` on splatted operands (`cranelift/codegen/src/isa/x64/lower.isle:1376-1445`) | **Confirmed suboptimal** — emits redundant `pshufd`/`vpshufd $0x50`/`$0xFA` on `splat` operands (both raw CLIF and Wasm `v128` locals wrapped in `bitcast.i8x16`/`bitcast.i32x4`). | **Implemented, tested, and benchmarked** in a single focused PR (commit `9a34124`). |
| **2** | `imul $I128 (uextend I64 x) (uextend I64 y)` emitting legacy `mul` instead of BMI2 `mulx` | **Already implemented & tested upstream.** `lower.isle:1286-1288` calls `(x64_mul $I64 false x y)`, and `inst.isle:2106-2113` already dispatches `x64_mul` with `signed=false` + `has_bmi2` to `x64_mulxq_rvm` (`mulxq`), returning swapped `(lo, hi)`. Covered by `cranelift/filetests/filetests/isa/x64/bmi2.clif:350` (`%extend_to_i128_mul_mulxq`). | **Do not file an issue or PR** — already solved upstream (including in `cranelift-codegen` 0.138.0). Note: `mulx` still architecturally reads one operand implicitly from `%rdx` (`movq %rdi, %rdx; mulxq %rsi, %rax, %rdx`), which is an x86-64 ISA constraint rather than a Cranelift bug. |

---

## 1. Cranelift / Wasmtime Contributor Policy & Accepted PR Norms

Key requirements verified directly against `docs/contributing.md`, `docs/contributing-development-process.md`, `docs/contributing-code-review.md`, `.github/pull_request_template.md`, and `.github/workflows/approved-contributors.yml`:

1. **Approved Contributors Gate (CRITICAL — live as of commit `b799537` / PR #15498):**
   - Wasmtime runs `bytecodealliance/approved-contributors@v0.2` (dry-run is **off**). PRs opened by GitHub accounts not yet on the allowlist are **automatically closed**.
   - **Required first step before opening the PR:** Post in `#cranelift` on Bytecode Alliance Zulip (`https://bytecodealliance.zulipchat.com/#narrow/stream/217117-cranelift`) **in your own human-written words** (no AI-generated text) briefly describing the optimization and asking to open a PR. Once a maintainer invites you to open the PR, they leave a `/vouch` comment on the PR to reopen it and add your GitHub account to the allowlist.
2. **Bytecode Alliance AI Tool Use Policy (`https://github.com/bytecodealliance/governance/blob/main/AI_TOOL_POLICY.md`):**
   - Only human contributors may be listed as authors (no `Co-authored-by:` for AI tools).
   - The submitting human must fully understand, verify, and take responsibility for every line of code, test, and prose. Write the Zulip message, issue, and PR description in your own voice (use the drafts below as technical reference rather than copy-pasting verbatim).
3. **PR & Commit Conventions:**
   - **Single-concern PRs:** One focused change per PR ("if it's difficult to summarize in one line, consider splitting").
   - **No DCO (`Signed-off-by:`) required.**
   - **Squash-merged via GitHub Merge Queue:** After review starts, add follow-up commits rather than force-pushing/rebasing unless requested. Include `prtest:full` in a commit message if you want full CI before the merge queue.
   - **Auto-assigned reviewers:** `CODEOWNERS` routes Cranelift changes to `@bytecodealliance/wasmtime-compiler-reviewers`; one Core Team approval is required.
4. **Cranelift Testing Conventions:**
   - Compile/disassembly tests live in `cranelift/filetests/filetests/isa/x64/*.clif` (`test compile precise-output`) and are blessed with **`CRANELIFT_TEST_BLESS=1`** (not `BLESS=1`).
   - Functional execution tests live in `cranelift/filetests/filetests/runtests/*.clif` (`test interpret` + `test run` across targets).
   - Run via `cargo test -p cranelift-codegen`, `cargo test -p cranelift-filetests`, and `cargo run -p cranelift-tools -- test cranelift/filetests/filetests`.

---

## 2. Ready-to-File GitHub Issue

*(Follows `.github/ISSUE_TEMPLATE/improvement.md`. Suggested labels: `cranelift`, `cranelift:area:x64`, `performance`.)*

**Title:** `cranelift: x64: elide redundant pshufd on splat operands in i64x2.extmul_{low,high}_i32x4_{s,u}`

#### Feature

Elide redundant `pshufd` / `vpshufd` (`$0x50` / `$0xFA`) instructions in the x64 ISLE lowering rules for `i64x2.extmul_{low,high}_i32x4_{s,u}` (`cranelift/codegen/src/isa/x64/lower.isle`) when an operand is a 32-bit `splat` (`i32x4` or `f32x4`), including through no-op XMM-to-XMM `bitcast`s emitted for Wasm `v128` locals.

#### Benefit

In SIMD multi-precision arithmetic (e.g. BigInt schoolbook multiply-accumulate), a 32-bit limb is splatted once outside the inner loop (`i32x4.splat`) and multiplied against each 4-limb vector via paired `i64x2.extmul_low_i32x4_u` and `i64x2.extmul_high_i32x4_u`.

Because `pmuldq`/`pmuludq` multiply lanes 0 and 2, the current lowering unconditionally emits `pshufd $0x50` (for `_low`) or `pshufd $0xFA` (for `_high`) on **both** operands. When an operand is a 32-bit `splat`, all four 32-bit lanes are already identical, so shuffling it is a pure no-op — wasting 2 vector shuffle instructions and an extra scratch XMM register on every inner-loop iteration.

On a standalone 2048-bit BigInt multiply-accumulate `.wat` kernel (AMD EPYC-Milan, pinned to CPU 2, median of 5):
- **-10.05%** retired instructions, **-10.40%** cycles, **-8.62%** wall time, **-10% inner-loop instructions** (20 -> 18).

#### Minimal Reproducer

**`.wat`:**
```wat
(module
  (func (export "extmul_pair_u") (param $a v128) (param $b_limb i32) (result v128)
    (local $bsplat v128)
    (local.set $bsplat (i32x4.splat (local.get $b_limb)))
    (i64x2.add
      (i64x2.extmul_low_i32x4_u (local.get $a) (local.get $bsplat))
      (i64x2.extmul_high_i32x4_u (local.get $a) (local.get $bsplat)))
  )
)
```

**`.clif` (matching Wasmtime's `v128` local lowering):**
```clif
function %extmul_pair_u(i32x4, i32) -> i64x2 {
block0(v0: i32x4, v1: i32):
    v2 = splat.i32x4 v1
    v3 = bitcast.i8x16 little v2
    v4 = bitcast.i32x4 little v3
    v5 = uwiden_low v0
    v6 = uwiden_low v4
    v7 = imul v5, v6
    v8 = uwiden_high v0
    v9 = uwiden_high v4
    v10 = imul v8, v9
    v11 = iadd v7, v10
    return v11
}
```

**Current x64 AVX2 disassembly (`wasmtime compile` + `wasmtime objdump`):**
```asm
vmovd        %edx, %xmm1
vpbroadcastd %xmm1, %xmm1
vpshufd      $0x50, %xmm0, %xmm2
vpshufd      $0x50, %xmm1, %xmm3   ; <-- redundant: all 4 i32 lanes of %xmm1 are identical
vpmuludq     %xmm3, %xmm2, %xmm2
vpshufd      $0xfa, %xmm0, %xmm0
vpshufd      $0xfa, %xmm1, %xmm1   ; <-- redundant
vpmuludq     %xmm1, %xmm0, %xmm0
vpaddq       %xmm0, %xmm2, %xmm0
```

**After fix:**
```asm
vmovd        %edx, %xmm1
vpbroadcastd %xmm1, %xmm1
vpshufd      $0x50, %xmm0, %xmm2
vpmuludq     %xmm1, %xmm2, %xmm2
vpshufd      $0xfa, %xmm0, %xmm0
vpmuludq     %xmm1, %xmm0, %xmm0
vpaddq       %xmm0, %xmm2, %xmm0
```

#### Implementation

Add a small `pure rec` ISLE helper `is_32x4_splat` and `x64_pshufd_i32x4` in `cranelift/codegen/src/isa/x64/lower.isle`, used by the four `i64x2.extmul_{high,low}_i32x4_{s,u}` lowering rules:
- `is_32x4_splat` matches `(splat (multi_lane 32 4) _)` and recurses through no-op XMM-to-XMM `(bitcast (is_xmm_type _) _ inner @ (value_type (is_xmm_type _)))`.
- `x64_pshufd_i32x4` returns `(put_in_xmm val)` when `is_32x4_splat` is true (reusing the already-lowered splat register without duplicating it across multiple uses or loop boundaries) and falls back to `(x64_pshufd val imm)` otherwise.

#### Alternatives

1. **Cancel `bitcast.T (bitcast.U x)` roundtrips in the egraph (`opts/`) first:** Worth considering independently, as Wasmtime emits `bitcast.i8x16` -> `bitcast.i32x4` around `v128` locals. However, looking through XMM-to-XMM bitcasts in `is_32x4_splat` is also sound for single-hop `f32x4 -> i32x4` bitcasts and works even at `opt_level = none`.
2. **Elide `pshufd` more broadly (e.g. `swiden_high`/`uwiden_high` of `i32x4`):** Can be done as a follow-up using the same helper once this focused change lands.

---

## 3. Ready-to-Open PR Description

**PR Title:** `x64: elide redundant pshufd on splat operands in i64x2.extmul_*_i32x4_*`

**Body:**
```markdown
This PR elides redundant `pshufd`/`vpshufd` (`$0x50` / `$0xFA`) instructions in the x64 lowering of `i64x2.extmul_{low,high}_i32x4_{s,u}` when an operand is a 32-bit `splat` (`i32x4` or `f32x4`).

### Why

`pmuldq` and `pmuludq` multiply the even 32-bit lanes (lanes 0 and 2), so the existing lowering shuffles both operands with `pshufd $0x50` (`_low`) or `pshufd $0xFA` (`_high`). When an operand comes from a 32-bit `splat` (such as a loop-invariant multiplier limb in SIMD BigInt multiply-accumulate), all four 32-bit lanes are already identical and the shuffle is a no-op.

Note that Wasmtime's Wasm-to-CLIF translator types `v128` locals as `i8x16`, which inserts a `bitcast.i8x16 little` -> `bitcast.i32x4 little` roundtrip between `i32x4.splat` and `i64x2.extmul_*_i32x4_*`. The `is_32x4_splat` helper looks through no-op XMM-to-XMM `bitcast`s so the optimization fires on real Wasm modules as well as direct CLIF.

### Changes

- `cranelift/codegen/src/isa/x64/lower.isle`:
  - Add `(decl pure rec is_32x4_splat (Value) bool)` matching `(splat (multi_lane 32 4) _)` through XMM-to-XMM `bitcast`s.
  - Add `(decl x64_pshufd_i32x4 (Value u8) Xmm)` returning `(put_in_xmm val)` when `is_32x4_splat` holds (reusing the single lowered splat register across multiple uses and loop boundaries), falling back to `(x64_pshufd val imm)`.
  - Use `x64_pshufd_i32x4` in the four `i64x2.extmul_{high,low}_i32x4_{s,u}` rules.
- `cranelift/filetests/filetests/isa/x64/simd-widen-mul.clif`:
  - Add `precise-output` compile tests covering splatted RHS, LHS, both operands, shared multi-use splat across `_low` + `_high`, and bitcast-wrapped Wasm-style splat.
- `cranelift/filetests/filetests/runtests/simd-extmul-splat.clif`:
  - Add `interpret` + `run` execution tests covering signed/unsigned low/high edge cases (`0x7fffffff`, `-0x80000000`, `0xffffffff`) on `x86_64` (baseline, `sse41`, `has_avx has_avx2`) and other targets.

### Disassembly & Benchmark

On `extmul_pair_u` (`wasmtime compile` + `wasmtime objdump`, x86_64 AVX2):
```diff
             vmovd   %edx, %xmm1
             vpbroadcastd %xmm1, %xmm1
             vpshufd $0x50, %xmm0, %xmm2
-            vpshufd $0x50, %xmm1, %xmm3
-            vpmuludq %xmm3, %xmm2, %xmm2
+            vpmuludq %xmm1, %xmm2, %xmm2
             vpshufd $0xfa, %xmm0, %xmm0
-            vpshufd $0xfa, %xmm1, %xmm1
             vpmuludq %xmm1, %xmm0, %xmm0
             vpaddq  %xmm0, %xmm2, %xmm0
```

On a standalone 2048-bit BigInt multiply-accumulate `.wat` kernel (AMD EPYC-Milan, `taskset -c 2`, median of 5):
- Instructions: `-10.05%` (4.08B -> 3.67B)
- Cycles: `-10.40%` (650M -> 582M)
- Wall time: `-8.62%` (200.7 ms -> 183.5 ms)

### Testing

- `cargo test -p cranelift-codegen` (207 unit tests + 22 doctests passed)
- `cargo test -p cranelift-filetests` (3 unit tests + 1 doctest passed)
- `clif-util test cranelift/filetests/filetests` (1442/1442 filetests passed)
```

---

## 4. Exact `lower.isle` Patch (`git diff main -- cranelift/codegen/src/isa/x64/lower.isle`)

Full 3-file patch (including blessed `simd-widen-mul.clif` and new `runtests/simd-extmul-splat.clif`) is saved at:
`/home/dev/work/wasmtime-cranelift-pr/0001-x64-elide-redundant-pshufd-on-splat-operands-in-i64x.patch` (commit `9a34124`).

```diff
diff --git a/cranelift/codegen/src/isa/x64/lower.isle b/cranelift/codegen/src/isa/x64/lower.isle
index e9c6c6f..4003094 100644
--- a/cranelift/codegen/src/isa/x64/lower.isle
+++ b/cranelift/codegen/src/isa/x64/lower.isle
@@ -1373,14 +1373,33 @@
             (hi Xmm (x64_pmulhw x2 y2)))
         (x64_punpckhwd lo hi)))
 
+;; Returns `true` if `val` is a 32-bit lane `splat` (`i32x4` or `f32x4`),
+;; looking through no-op XMM-to-XMM `bitcast`s (such as the `i32x4 -> i8x16 ->
+;; i32x4` roundtrips emitted for Wasm `v128` locals).
+(decl pure rec is_32x4_splat (Value) bool)
+(rule 0 (is_32x4_splat _) false)
+(rule 1 (is_32x4_splat (splat (multi_lane 32 4) _)) true)
+(rule 1 (is_32x4_splat (bitcast (is_xmm_type _) _ inner @ (value_type (is_xmm_type _))))
+        (is_32x4_splat inner))
+
+;; Helper to prepare an `i32x4` operand for `pmuldq`/`pmuludq` (which multiply
+;; lanes 0 and 2). When the operand is a 32-bit `splat`, all four 32-bit lanes
+;; are identical so the `pshufd` is redundant.
+(decl x64_pshufd_i32x4 (Value u8) Xmm)
+(rule 0 (x64_pshufd_i32x4 val imm)
+        (x64_pshufd val imm))
+(rule 1 (x64_pshufd_i32x4 val _imm)
+        (if-let true (is_32x4_splat val))
+        (put_in_xmm val))
+
 ;; Special case for `i64x2.extmul_high_i32x4_s`.
 (rule 1 (lower (imul (multi_lane 64 2) (swiden_high _ (and (value_type (multi_lane 32 4))
                                                x))
                              (swiden_high _ (and (value_type (multi_lane 32 4))
                                                y))))
       (if-let true (has_sse41))
-      (let ((x2 Xmm (x64_pshufd x 0xFA))
-            (y2 Xmm (x64_pshufd y 0xFA)))
+      (let ((x2 Xmm (x64_pshufd_i32x4 x 0xFA))
+            (y2 Xmm (x64_pshufd_i32x4 y 0xFA)))
         (x64_pmuldq x2 y2)))
 
 ;; Special case for `i32x4.extmul_low_i16x8_s`.
@@ -1400,8 +1419,8 @@
                              (swiden_low _ (and (value_type (multi_lane 32 4))
                                               y))))
       (if-let true (has_sse41))
-      (let ((x2 Xmm (x64_pshufd x 0x50))
-            (y2 Xmm (x64_pshufd y 0x50)))
+      (let ((x2 Xmm (x64_pshufd_i32x4 x 0x50))
+            (y2 Xmm (x64_pshufd_i32x4 y 0x50)))
         (x64_pmuldq x2 y2)))
 
 ;; Special case for `i32x4.extmul_high_i16x8_u`.
@@ -1420,8 +1439,8 @@
                                                x))
                              (uwiden_high _ (and (value_type (multi_lane 32 4))
                                                y))))
-      (let ((x2 Xmm (x64_pshufd x 0xFA))
-            (y2 Xmm (x64_pshufd y 0xFA)))
+      (let ((x2 Xmm (x64_pshufd_i32x4 x 0xFA))
+            (y2 Xmm (x64_pshufd_i32x4 y 0xFA)))
         (x64_pmuludq x2 y2)))
 
 ;; Special case for `i32x4.extmul_low_i16x8_u`.
@@ -1440,8 +1459,8 @@
                                               x))
                              (uwiden_low _ (and (value_type (multi_lane 32 4))
                                               y))))
-      (let ((x2 Xmm (x64_pshufd x 0x50))
-            (y2 Xmm (x64_pshufd y 0x50)))
+      (let ((x2 Xmm (x64_pshufd_i32x4 x 0x50))
+            (y2 Xmm (x64_pshufd_i32x4 y 0x50)))
         (x64_pmuludq x2 y2)))
```

---

## 5. CPU-2 Benchmark Report & Test Results

### Methodology
- **Host:** Linux x86_64, AMD EPYC-Milan (Zen 3, AVX2/BMI2/SSE4.1), KVM guest.
- **Pinning & Counters:** `taskset -c 2 perf stat -x, -e instructions:u,cycles:u`
- **Binaries:** Identical release builds of `wasmtime` (`--no-default-features --features "run,compile,objdump,wat,cranelift"`) from upstream `main` (`e7238f7`, **Before**) vs commit `9a34124` (**After**).
- **Execution:** Precompiled `.cwasm` (`--allow-precompiled`, zero JIT compile overhead in timed loop), 5 interleaved before/after runs per benchmark, reporting medians. Both binaries verified to return identical checksum `-310685648390485280`.

### Performance Table (Median of 5, CPU 2)

| Benchmark | Metric | Before (`e7238f7`) | After (`9a34124`) | Delta |
|-----------|--------|--------------------|-------------------|-------|
| **256-bit BigInt** (`bench_256`, 2,000,000 iters, 8×8 limbs) | `instructions:u` | 870,244,195 | 806,244,380 | **-7.35%** (-64.00M) |
| | `cycles:u` | 377,150,450 | 377,041,081 | -0.03% |
| | IPC | 2.307 | 2.138 | -0.169 |
| | Wall time | 125.94 ms | 125.87 ms | -0.06% |
| **2048-bit BigInt** (`bench_2048`, 200,000 iters, 64×64 limbs) | `instructions:u` | 4,076,244,838 | 3,666,644,781 | **-10.05%** (-409.60M) |
| | `cycles:u` | 650,069,423 | 582,472,696 | **-10.40%** |
| | IPC | 6.270 | 6.295 | +0.024 |
| | Wall time | 200.74 ms | 183.45 ms | **-8.62%** |

*Microarchitectural note:* On 256-bit (`n_vecs = 2`), the inner loop has only 2 iterations, so execution time is latency-bound on store-to-load forwarding across consecutive overlapping `acc[j]` updates in the outer loop (while retired instructions still drop by exactly 64,000,000 = 2 `vpshufd` × 2 × 8 × 2,000,000). On 2048-bit (`n_vecs = 16`), the inner loop is throughput-bound, so eliminating 2 `vpshufd` per iteration (409,600,000 retired instructions) translates directly into **-10.40% cycles** and **-8.62% wall time**.

### Code Size (`readelf -sW`)

| Function | Before | After | Delta |
|----------|--------|-------|-------|
| `extmul_pair_u` (`wasm[0]::function[0]`) | 50 B | 40 B | **-20.0%** (-10 B) |
| `mulacc_simd` (`wasm[0]::function[2]`) | 171 B | 161 B | **-5.8%** (-10 B; inner loop 20 -> 18 insns, -10.0%) |

### Inner-Loop Disassembly Diff (`mulacc_simd`, AVX2)

```diff
             vmovdqu (%rax, %r9), %xmm2
             vpshufd $0x50, %xmm1, %xmm3
-            vpshufd $0x50, %xmm0, %xmm4
-            vpmuludq %xmm4, %xmm3, %xmm3
+            vpmuludq %xmm0, %xmm3, %xmm3
             vpaddq  %xmm3, %xmm2, %xmm2
             vmovdqu %xmm2, (%rax, %r9)
             vmovdqu 0x10(%rax, %r9), %xmm2
             vpshufd $0xfa, %xmm1, %xmm1
-            vpshufd $0xfa, %xmm0, %xmm3
-            vpmuludq %xmm3, %xmm1, %xmm1
+            vpmuludq %xmm0, %xmm1, %xmm1
             vpaddq  %xmm1, %xmm2, %xmm1
             vmovdqu %xmm1, 0x10(%rax, %r9)
```

### Verification Suite (Commit `9a34124`)

- `cargo test -p cranelift-codegen`: **207 passed**, 0 failed (unit tests); **22 passed**, 0 failed, 4 ignored (doctests)
- `cargo test -p cranelift-filetests`: **3 passed**, 0 failed (unit tests); **1 passed**, 0 failed (doctest)
- `target/debug/clif-util test cranelift/filetests/filetests`: **1442 / 1442 filetests passed** (including all 224 `isa/x64` tests and the new `runtests/simd-extmul-splat.clif` across interpreter, x86_64 baseline, SSE4.1, AVX+AVX2, Pulley32, Pulley64)
