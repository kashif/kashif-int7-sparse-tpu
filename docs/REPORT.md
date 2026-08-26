# Int7+1 Sparse TPU — Engineering Report

**Date:** 2026-08-26 (serialized single-PE revision; K=8 revision 2026-07-15; original 2026-07-14)
**Target:** Tiny Tapeout TTSKY26c, 1×2 tile, SkyWater SKY130A
**Top module:** `tt_um_kashif_int7_sparse_tpu`
**Clock:** 5 MHz (SPI SCLK <= clk/6)
**Result:** 9 cocotb tests passing (RTL + GL); measured 69.4% GPL / 60.3%
effective on 1×2 (down from 69.5% GPL / 59.7% effective on 2×2 for the
original 9-PE parallel array — ~52% total chip area reduction)

---

## 1. Objective

Implement Roune's "Int7+1" concept: a 7-bit integer multiplier with
1:2 structured sparsity baked into the data format. The 8th bit that
a regular INT8 weight would use for precision is repurposed as a
sparsity select bit — giving 50% sparsity for free, with no pruning
step and no separate sparsity index.

A later revision (this document) re-architects *how* that datapath is
executed — from a spatial 9-PE systolic array down to one time-multiplexed
PE — to shrink the design from a 2×2 to a 1×2 tile. The numerics are
untouched: same Int7+1 format, same 1:2 sparsity, same K=8/dense K=4, same
exact 14-bit accumulation, same MXFP6-E2M3 element-exactness, same golden
model, same 9/9 tests passing bit-for-bit.

## 2. Design Metrics

| Metric | Value |
|--------|-------|
| PE count | 1, time-multiplexed across all 9 (row,col) outputs |
| Weight format | Int7+1: {select, value[6:0]}, 8-bit |
| Activation format | INT4 pairs {a_odd, a_even}, 8-bit |
| Multiplier | 7×4-bit signed + 4-bit 2:1 mux (one instance, reused) |
| Sparsity | 50% baked in (1:2 structured) |
| Accumulator | 14-bit signed (exact: sparse max 2048, dense max 4096), per-output in result_mem |
| Contraction depth K | 8 (4 pair steps, each advancing 2 steps); int8 dense K=4 |
| Computation | True GEMM: C = A(3×8) × W(8×3) = C(3×3) |
| RUN latency | ~45 cycles (9 outputs x (4 accumulate + 1 commit)) |
| Tile size | 1×2 (measured 69.4% GPL / 60.3% effective) |
| I/O protocol | SPI (16-bit instructions, LSB-first); MISO streams the full 126-bit result set |
| On-chip memory | Yes (weights + activations, reused across RUNs) |

## 3. Architecture

### Why one PE instead of nine

The original design ported the silicon-proven reference
([MILOUDIAS/IEEE_ttsky_mini_tpu_spi](https://github.com/MILOUDIAS/IEEE_ttsky_mini_tpu_spi))
architecture directly: a 3×3 output-stationary systolic array, activations
flowing right, weights flowing down, a skewed 8-cycle wavefront. Measuring
real sky130 synthesis showed the PE array was the dominant cost: `pe.v`'s
three registers (`a_reg[7:0]`, `b_reg[7:0]`, `c_reg[13:0]` = 30 bits) times
9 PEs is 270 bits of flip-flops, and the 7×4 signed multiplier (a real
hardware multiplier, not a shift-add datapath) was replicated 9x on top of
that — the single biggest cost in the whole design.

None of that parallelism was earning its keep. A RUN's operands take
~1500 SPI clocks to load (16-bit instructions, SCLK <= clk/6); the RUN
itself, even fully serialized to one PE, takes ~45 cycles — under 5% of
the load time. Spatial parallelism was free-to-remove area, not a
performance requirement, and removing 8 of 9 copies of a real multiplier
(rather than fp4-sparse's shift-add datapath) paid off proportionally
more: measured area fell ~52%, versus fp4-sparse's ~47% for the same
transform.

### The new architecture

One `pe` instance, reused for every output. `control.v`'s sequencer walks
`(cur_row, cur_col)` row-major through the 9 outputs; for each, `step`
counts 0..3 across the weight-byte slots, driving 4 accumulate cycles into
the PE's own `c_reg`, then a 1-cycle commit that latches the finished
value into `result_mem[cur_row][cur_col]` and clears the PE for the next
output. `pe.v` itself is byte-for-byte unchanged — same select-bit mux,
same 7×4 multiplier, same 14-bit accumulator, same accumulator bound (max
|acc| = 2048 sparse / 4096 dense). `a_out`/`b_out` (the old systolic
pass-through ports) are left unconnected; synthesis drops the now-dead
forwarding registers automatically.

With no skewed wavefront to feed, `memory_a`/`memory_b` collapsed from
three concurrent per-row/column read ports to a single port each,
addressed directly by `(row-or-col, step)`.

Because STORE can read any output at any time after a RUN, and because
`spi.v`'s MISO path streams the *entire* 126-bit result set as a flat
combinational bus after every RUN (a capability the original array's
`data_out` provided that this chip's SPI, unlike fp4-sparse's, actually
uses), the design still needs somewhere to hold all 9 finished results —
`result_mem.v`, a 9×14-bit array addressed by `(row,col)`, async-reset
like `pe.v`'s old accumulators. It exposes both an addressed read port
(for STORE) and a flat 126-bit `data_out_flat` in the exact same row-major
bit order the old `array.v` used (`data_out[14*(row*3+col) +: 14]`), so
`spi.v` and `project.v` needed zero changes — the MISO capability is
preserved exactly.

See `Architecture.drawio` and `Dataflow.drawio`.

### Dataflow: Output-Stationary Systolic Wavefront (original, superseded)

The original design's wavefront: line `i` active during counter cycles
`[i+1, i+4]`, activations flowing right, weights flowing down, results
accumulating in place — described here for the record; superseded by the
sequencer above.

## 4. Key Engineering Decisions

- **Int7+1 format proposed by Roune himself.** Unchanged. An 8-bit format
  where the first bit indicates the position of the non-zero entry (out
  of the next two entries) and the remaining 7 bits are the integer
  value.
- **Dense mode(s).** Unchanged: Int7 dense (select=0 for all weights,
  half throughput) and native int8 dense (RUN flag, K=4) both still run
  on the same single PE, at their original relative throughput (sparse
  gets K=8 in the time dense gets K=4 — the 2x claim is unaffected by
  serialization since both modes take the same 4-cycles-per-output
  schedule).
- **14-bit exact accumulators.** Unchanged. 4 MAC steps either mode; no
  truncation.
- **Element-exact MXFP6 (E2M3).** Unchanged; the E2M3-to-Int7 conversion
  is a host-side quantizer concern, entirely independent of PE count.
- **K deepened 6 -> 8 (2026-07-15), then the array serialized 9 PEs -> 1
  (this revision, 2026-08-26).** Two separate, independently-measured
  optimization passes:
  1. The K=8 deepening (+63 flops) aligned the chip to NVFP4/MXFP4 block
     sizes with no padding — see the original §"Key Engineering
     Decisions" below.
  2. That still left the design at 59.7% effective utilization on 2×2 —
     the same structural situation the companion fp4-sparse chip hit
     (see that chip's REPORT.md §4 for the full memory-read-mux
     investigation that preceded this). The out-of-the-box move: stop
     asking "how do we shrink the memory reads" and ask why the design
     needed 9 concurrent PEs at all, given RUN latency is invisible
     against SPI load time either way. Serializing to one PE cut total
     chip area ~52% (43355 -> 20651 sq-um-equivalent) and brought
     effective utilization to 28.5% on 2×2 / 60.3% on 1×2 — comfortably
     under the fleet's <=65% placement rule, confirmed by a real CI run
     (gds + gl_test + precheck, all green) at `tiles: "1x2"`.
- **Receive-only SPI**: not applicable to this chip — it keeps its MISO
  readback path (unlike the fp4-sparse/ternary chips), and that
  capability is fully preserved through the serialization (§3).
- **CLOCK_PERIOD = 100 ns** in config.json matches the real 5 MHz clock.
- **Constant pins via two shared (* keep *) FFs** — avoids conb/VGND LVS
  merges (reference REPORT.md) without per-pin registers.

## 5. Verification

Golden model is an independent dense matmul built from first principles
(decode {select, e2m1} codes into a dense 8x3 matrix via the E2M1 value
table, then plain Python matrix multiply) — it shares no structure with
the RTL, and is unchanged by the serialization.

### Test Suite (9 tests, all passing)

| Test | What it verifies |
|------|-----------------|
| `test_known_matmul` | Hand-checked 3×8 × 8×3 matmul |
| `test_select_bit_semantics` | Select bit picks k=2j (sel=0) or k=2j+1 (sel=1) |
| `test_not_degenerate` | Equal-sum inputs give different results (regression) |
| `test_run_clears_accumulators` | Double RUN doesn't double results — exercises `result_mem` reuse across RUNs |
| `test_random` | 12 seeded random trials (3 for GL) |
| `test_dense_mode` | Int7 dense via select=0 (Roune's dense format) |
| `test_dense_int8_mode` | Native int8 dense incl. -128/127, garbage slots ignored, per-RUN mode |
| `test_mxfp6_e2m3_dense` | Chip == 8x true E2M3 dot (spec formula), all 64 codes fit Int7, E8M0 dequant exact |
| `test_mxfp6_e2m3_sparse` | Same element-exactness through the 1:2-sparse path; agrees with Int7+1 golden |

Gate-level: `GATES=yes` runs the same suite (3 random trials) against the
synthesized netlist. The SPI driver's post-instruction wait was widened
from 12 to 60 cycles to cover RUN's new ~45-cycle worst case (was 8
cycles for the parallel array) — a testbench timing parameter only, no
effect on real SPI/clock timing.

## 6. HDL Guide Compliance

Per [tinytapeout.com/hdl/important/](https://tinytapeout.com/hdl/important/):

- ✅ Top module named `tt_um_kashif_int7_sparse_tpu` (unique, with username)
- ✅ Exact module port definition matching TT template
- ✅ No `initial` blocks; all flops have async reset
- ✅ All outputs assigned (`uo_out`, `uio_out`, `uio_oe`)
- ✅ `(* keep *)` FFs for unused output pins (LVS safety)
- ✅ `_unused` wire for unused inputs
- ✅ `default_nettype none`
- ✅ No `config.tcl` modifications

## 7. Known Limitations

- **SPI-bound**: instruction transfer dominates each matmul; serialization
  made this explicit rather than hidden — the design now spends its whole
  RUN budget on it deliberately
- **SCLK domain crossing unsynchronized**: metastability risk if SCLK > clk/6
- **No ReLU by design**: activation functions are host-side (only correct
  after cross-tile accumulation and bias)

## 8. File Structure

```
src/
  project.v     # Top-level TT module
  pe.v          # Processing element: Int7+1 weight + INT4 MAC (one instance)
  control.v     # Instruction decode + (row,col,step) sequencer
  tpu.v         # TPU top (control + memories + ONE PE + result memory + output mux)
  spi.v         # SPI slave (16-bit instructions, 126-bit MISO readback)
  memory_a.v    # Activation memory (3×8 INT4), single-port read
  memory_b.v    # Weight memory (3×4 Int7+1 bytes), single-port read
  result_mem.v  # 9×14-bit result store, addressed by (row,col)
docs/
  info.md                # Datasheet (protocol, comparison table)
  REPORT.md               # This file
  Architecture.drawio    # Architecture diagram
  Dataflow.drawio        # Dataflow diagram
test/
  tb.v                   # Verilog testbench
  test.py                # 9 cocotb tests
  Makefile               # icarus/cocotb build
info.yaml                # TT metadata: 1x2 tile, 5MHz, SKY130A
```

## 9. Design Rationale (from Roune's document)

Key principles from Roune's "Designing AI Chip Software and Hardware" (2026):

- **Int7+1 format proposed by Roune himself** (Structured sparsity section):
  "I would heavily investigate the possibility of 1:2 sparsity coupled with
  7 bit integer arithmetic. This allows a particularly simple and appealing
  data format: an 8 bit format where the first bit indicates the position of
  the non-zero entry (out of the next two entries) and the remaining 7 bits
  are the bits of that integer entry."

- **"This simple Int7+1 sparse format could, potentially, be the end-state
  for AI inference numerics for many years to come"** (Structured sparsity
  section): Strong validation of the design direction.

- **Dense mode** (Structured sparsity section): "The dense format would just
  set the upper 8th bit to zero." Our design supports this — setting
  `select=0` for all weights gives dense operation at half throughput. Roune
  also suggests optionally supporting INT8 for dense: "you might choose to
  support int8 for the dense format" since "int7 can do pretty much any model
  int8 can, if quantization is done properly."

- **Sparsity for weights only** (Structured sparsity section): "sparsity works
  well for weights, it is much less attractive for activations." Our design
  correctly applies the select bit only to weights; activations are always
  dense INT4.

- **"8 bits is always sufficient for inference"** (Numerics section): Our
  7-bit weights + 4-bit activations are well within the sufficient range.

- **Element-exact MXFP6 (E2M3) for free**: E2M3 values map exactly to 7-bit
  signed integers in the x8 domain (max |60| < 64) — the same fixed-point
  pre-alignment FPGA tensor blocks use for MXFP (arXiv:2607.13898). The host
  converts E2M3 weights to Int7 values and applies E8M0 block scales to the
  exact partial sums; no RTL involvement.

- **Parametrize vector width** (Mono-sized arrays section): "parametrize also
  your hardware design on the vector width... Testing and debugging a 2-wide
  chip is easier than debugging a 256-wide chip." Now doubly true: the
  design parametrizes all the way down to a single PE.

- **"Not all systolic arrays are made equal"** (Numerics section): The 1:2
  sparsity gives 2× throughput per multiplier — "a big decrease in
  power-per-operation" with "only a very modest increase in chip area." The
  serialization insight is a corollary Roune's document doesn't cover
  directly: on a SPI-bound TinyTapeout design, spatial parallelism itself
  is often not earning the area it costs.

## 10. References

- [Roune, "Designing AI Chip Software and Hardware" (2026)](https://docs.google.com/document/d/1dZ3vF8GE8_gx6tl52sOaUVEPq0ybmai1xvu3uk89_is/edit) — Section "Structured sparsity for systolic arrays"
- [NVIDIA 2:4 Structured Sparsity in Ampere (blog)](https://developer.nvidia.com/blog/structured-sparsity-in-the-nvidia-ampere-architecture-and-applications-in-search-engines/) — Training recipe: train dense → prune to pattern → retrain with masked weights. Same recipe applies to 1:2.
- [NVIDIA 2:4 paper (Mishra et al. 2021, arXiv:2104.08378)](https://arxiv.org/abs/2104.08378)
- [Jack of All Scales: A Versatile FPGA Tensor Block for MXFP Precisions (arXiv:2607.13898)](https://arxiv.org/abs/2607.13898) — MXFP-to-fixed-point pre-alignment; E2M3 -> 7 signed bits
- [PFW TPU](https://github.com/wangantian/pfw_tpu) — INT8 2×2 systolic, TT SKY26b
- [Mini-TPU v2](https://github.com/MILOUDIAS/IEEE_ttsky_mini_tpu_spi) — INT4 3×3 systolic, TT SKY26b
- [TT HDL Guide](https://tinytapeout.com/hdl/) — FPGA-to-ASIC considerations
- [TT Tech Specs](https://tinytapeout.com/specs/) — Clock, GPIO, memory constraints
- [Companion design: FP4 Sparse Mini-TPU](https://github.com/kashif/kashif-fp4-sparse-tpu) — the sibling chip whose memory-read-mux investigation and serialization insight this revision reuses
- [Companion design: NVFP4 Ternary TPU](https://github.com/kashif/kashif-fp4-ternary-tpu)
