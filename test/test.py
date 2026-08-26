# SPDX-FileCopyrightText: (c) 2026 Kashif
# SPDX-License-Identifier: Apache-2.0
#
# Int7+1 sparse mini-TPU tests.
#
# The golden model is an INDEPENDENT dense matrix multiply built from
# first principles (decode Int7+1 bytes into a dense 8x3 matrix, then
# plain C = A @ W) — it shares no structure with the RTL, so it cannot
# "pass artificially" by mirroring implementation quirks.

import os
import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles

GL_TEST = bool(os.environ.get("GATES") == "yes")

N = 3      # array is N x N
K = 8      # contraction depth (K/2 = 4 Int7+1 pair slots)

OP_RUN   = 0b01
OP_LOAD  = 0b10
OP_STORE = 0b11

# SPI pin positions within ui_in
PIN_MOSI = 0
PIN_CS   = 1
PIN_SCLK = 2

# SCLK half-period in clk cycles (SCLK = clk/8, well under the clk/6 limit)
SCLK_HALF = 4


# ----------------------------------------------------------------------
# Instruction encoding (16 bits, sent LSB-first)
# ----------------------------------------------------------------------

def instr_load_a(row, elem, value):
    return (OP_LOAD << 14) | (0 << 13) | (row << 11) | (elem << 8) | (value & 0xF)


def instr_load_b(col, slot, byte):
    return (OP_LOAD << 14) | (1 << 13) | (col << 11) | (slot << 8) | (byte & 0xFF)


def instr_run(dense=0):
    return (OP_RUN << 14) | (dense << 13)


def instr_store(row, col, byte_sel):
    return (OP_STORE << 14) | (byte_sel << 13) | (row << 11) | (col << 9)


# ----------------------------------------------------------------------
# Golden model
# ----------------------------------------------------------------------

def int7p1_decode(byte):
    """{select, value[6:0]} -> (select, signed value)."""
    select = (byte >> 7) & 1
    value = byte & 0x7F
    if value & 0x40:
        value -= 0x80
    return select, value


def decode_weights(wbytes):
    """12 Int7+1 bytes (wbytes[col][slot]) -> dense 8x3 signed matrix."""
    W = [[0] * N for _ in range(K)]
    for c in range(N):
        for j in range(K // 2):
            sel, val = int7p1_decode(wbytes[c][j])
            W[2 * j + sel][c] = val
    return W


def golden_matmul(A, wbytes):
    """C = A (3x8 signed INT4) x dense(W) (8x3). Exact — max |C| = 2048."""
    W = decode_weights(wbytes)
    return [[sum(A[i][k] * W[k][c] for k in range(K)) for c in range(N)]
            for i in range(N)]


def golden_dense_int8(A, wbytes):
    """int8 dense mode: each byte is a full int8 weight for ONE step;
    only even activation slots (elements 0, 2, 4, 6) participate (K=4).
    Exact — max |C| = 4 * 128 * 8 = 4096, fits 14-bit signed."""
    def s8(b):
        return b - 256 if b & 0x80 else b
    return [[sum(A[i][2 * j] * s8(wbytes[c][j]) for j in range(K // 2))
             for c in range(N)] for i in range(N)]


# ----------------------------------------------------------------------
# MXFP6 (E2M3) golden decode — element-exact mapping into Int7
#
# Decoded from the OCP MX spec formula from first principles (NOT from
# the docs table, so the two derivations check each other):
#   normal (E>0):    (-1)^S * 2^(E-bias) * (1 + M/8),  bias = 1
#   subnormal (E=0): (-1)^S * 2^(1-bias) * (M/8)
# ----------------------------------------------------------------------

def e2m3_value(code6):
    """6-bit E2M3 {S, E[1:0], M[2:0]} -> exact float value."""
    sign = (code6 >> 5) & 1
    E = (code6 >> 3) & 0x3
    M = code6 & 0x7
    val = (M / 8.0) if E == 0 else (1 + M / 8.0) * 2.0 ** (E - 1)
    return -val if sign else val


def e2m3_to_int7(code6):
    """E2M3 -> x8-domain signed integer; must fit the Int7 container."""
    x8 = e2m3_value(code6) * 8
    assert x8 == int(x8), f"E2M3 {code6:#04x} not exact in x8 domain"
    assert -64 <= int(x8) <= 63, f"E2M3 {code6:#04x} outside Int7"
    return int(x8)


# ----------------------------------------------------------------------
# SPI driver
# ----------------------------------------------------------------------

async def spi_send(dut, instr):
    """Bit-bang one 16-bit instruction, LSB-first, sampled on SCLK rising."""
    def drive(mosi, cs, sclk):
        dut.ui_in.value = (mosi << PIN_MOSI) | (cs << PIN_CS) | (sclk << PIN_SCLK)

    drive(0, 0, 0)
    await ClockCycles(dut.clk, SCLK_HALF)
    for i in range(16):
        bit = (instr >> i) & 1
        drive(bit, 0, 0)                      # setup MOSI while SCLK low
        await ClockCycles(dut.clk, SCLK_HALF)
        drive(bit, 0, 1)                      # rising edge samples the bit
        await ClockCycles(dut.clk, SCLK_HALF)
    drive(0, 1, 0)                            # CS high between instructions
    # Leave time for the clk-domain data_ready pulse and execution.
    # RUN now time-multiplexes one PE across all 9 outputs: 1 issue
    # cycle + 9 x (4 accumulate + 1 commit) = 46 cycles worst case;
    # this gap covers it with margin.
    await ClockCycles(dut.clk, 60)


async def hw_reset(dut):
    dut.ena.value = 1
    dut.ui_in.value = 1 << PIN_CS   # CS idle high
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 10)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 5)


# ----------------------------------------------------------------------
# High-level operations
# ----------------------------------------------------------------------

async def load_operands(dut, A, wbytes):
    for i in range(N):
        for k in range(K):
            await spi_send(dut, instr_load_a(i, k, A[i][k]))
    for c in range(N):
        for j in range(K // 2):
            await spi_send(dut, instr_load_b(c, j, wbytes[c][j]))


async def read_result(dut, row, col):
    await spi_send(dut, instr_store(row, col, 0))
    low = int(dut.uo_out.value)
    await spi_send(dut, instr_store(row, col, 1))
    high = int(dut.uo_out.value)
    val = ((high & 0x3F) << 8) | low        # 14-bit signed accumulator
    if val & 0x2000:
        val -= 0x4000
    return val


async def run_matmul(dut, A, wbytes, dense=0):
    await load_operands(dut, A, wbytes)
    await spi_send(dut, instr_run(dense))
    return [[await read_result(dut, i, c) for c in range(N)] for i in range(N)]


def check(dut, got, expected, label):
    for i in range(N):
        for c in range(N):
            assert got[i][c] == expected[i][c], (
                f"{label}: C[{i}][{c}] expected {expected[i][c]}, "
                f"got {got[i][c]} (full: got={got} expected={expected})")


def start_clock(dut):
    cocotb.start_soon(Clock(dut.clk, 100, unit="ns").start())


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------

@cocotb.test()
async def test_known_matmul(dut):
    """Hand-checked matmul: distinct weights and activations."""
    start_clock(dut)
    await hw_reset(dut)

    # A[i][k] = small distinct values
    A = [[1, 2, -1, 3, 0, -2, 4, -5],
         [0, 1, 2, -3, 1, 1, -8, 7],
         [-1, -1, 2, 2, -4, 3, 5, -6]]
    # wbytes[col][slot]: mix of select=0 and select=1
    wbytes = [[0x03, 0x85, 0x02, 0x8A],  # col 0: W[0]=3, W[3]=5, W[4]=2, W[7]=10
              [0xFE, 0x04, 0x81, 0x1B],  # col 1: W[1]=-2, W[2]=4, W[5]=1, W[6]=27
              [0x7F, 0x00, 0xC0, 0xB3]]  # col 2: W[0]=-1, (zero), W[5]=-64, W[7]=51

    results = await run_matmul(dut, A, wbytes)
    dut._log.info(f"results: {results}")
    check(dut, results, golden_matmul(A, wbytes), "known")
    dut._log.info("known matmul PASSED")


@cocotb.test()
async def test_select_bit_semantics(dut):
    """The select bit must pick position k=2j (0) or k=2j+1 (1)."""
    start_clock(dut)
    await hw_reset(dut)

    # Activations distinct at every k so misrouting is visible
    A = [[1, 2, 3, 4, 5, 6, 7, -8],
         [7, -8, -7, -6, -5, -4, -3, -2],
         [-3, -2, -1, 1, 2, 3, 4, 5]]

    # Single weight: value 5 in col 0 slot 1 (covers k=2,3)
    for sel in (0, 1):
        wbytes = [[0x00, (sel << 7) | 0x05, 0x00, 0x00],
                  [0x00, 0x00, 0x00, 0x00],
                  [0x00, 0x00, 0x00, 0x00]]
        results = await run_matmul(dut, A, wbytes)
        for i in range(N):
            expected = 5 * A[i][2 + sel]
            assert results[i][0] == expected, (
                f"sel={sel}: C[{i}][0] expected {expected}, got {results[i][0]}")
            assert results[i][1] == 0 and results[i][2] == 0
    dut._log.info("select-bit semantics PASSED")


@cocotb.test()
async def test_not_degenerate(dut):
    """Two activation matrices with identical row sums must give
    different results — guards against the w*sum(acts) failure mode
    the previous design had."""
    start_clock(dut)
    await hw_reset(dut)

    A1 = [[1, 2, 3, 4, 5, 6, 7, -8]] * 3
    A2 = [[-8, 7, 6, 5, 4, 3, 2, 1]] * 3    # same row sums, reversed order
    wbytes = [[0x01, 0x02, 0x03, 0x04],     # W[0]=1, W[2]=2, W[4]=3, W[6]=4
              [0x81, 0x82, 0x83, 0x84],     # W[1]=1, W[3]=2, W[5]=3, W[7]=4
              [0x40, 0x00, 0x00, 0x00]]     # W[0]=-64

    r1 = await run_matmul(dut, A1, wbytes)
    r2 = await run_matmul(dut, A2, wbytes)
    check(dut, r1, golden_matmul(A1, wbytes), "A1")
    check(dut, r2, golden_matmul(A2, wbytes), "A2")
    assert r1 != r2, ("equal-sum inputs gave identical outputs — "
                      "design has collapsed to w*sum(acts) again")
    dut._log.info("non-degeneracy PASSED")


@cocotb.test()
async def test_run_clears_accumulators(dut):
    """Each RUN starts from zero — results must not double on rerun."""
    start_clock(dut)
    await hw_reset(dut)

    A = [[1, 1, 2, 2, 3, 3, 4, 4],
         [4, 4, 5, 5, 6, 6, 7, 7],
         [-1, -2, -3, -4, -5, -6, -7, -8]]
    wbytes = [[0x07, 0x87, 0x07, 0x87],
              [0x86, 0x06, 0x86, 0x06],
              [0x05, 0x85, 0x05, 0x85]]

    expected = golden_matmul(A, wbytes)
    await load_operands(dut, A, wbytes)
    await spi_send(dut, instr_run())
    await spi_send(dut, instr_run())    # second RUN, same operands
    results = [[await read_result(dut, i, c) for c in range(N)]
               for i in range(N)]
    check(dut, results, expected, "rerun")
    dut._log.info("accumulator clear PASSED")


@cocotb.test()
async def test_random(dut):
    """Randomized full-coverage trials against the golden model."""
    start_clock(dut)
    await hw_reset(dut)

    rng = random.Random(0x1247)
    trials = 3 if GL_TEST else 12

    for t in range(trials):
        A = [[rng.randint(-8, 7) for _ in range(K)] for _ in range(N)]
        wbytes = [[rng.randint(0, 255) for _ in range(K // 2)]
                  for _ in range(N)]
        results = await run_matmul(dut, A, wbytes)
        check(dut, results, golden_matmul(A, wbytes), f"trial {t}")
        dut._log.info(f"trial {t} OK")

    dut._log.info(f"random test PASSED ({trials} trials)")


@cocotb.test()
async def test_dense_mode(dut):
    """Dense mode: all select bits = 0 (Roune: 'set the upper 8th bit to zero').
    Only even positions (k=2j) get values; odd positions are always zero.
    This gives dense operation at half throughput — same as NVIDIA's dense
    mode for 2:4 sparsity.
    """
    start_clock(dut)
    await hw_reset(dut)

    A = [[1, 2, 3, 4, 5, 6, 7, 8],
         [-1, -2, -3, -4, -5, -6, -7, -8],
         [7, -8, 7, -8, 7, -8, 7, -8]]

    # All select=0: only k=0,2,4,6 get values; k=1,3,5,7 are always zero
    wbytes = [[0x03, 0x05, 0x07, 0x09],  # col 0: W[0]=3, W[2]=5, W[4]=7, W[6]=9
              [0x7E, 0x7C, 0x7A, 0x78],  # col 1: W[0]=-2, W[2]=-4, W[4]=-6, W[6]=-8
              [0x01, 0x02, 0x03, 0x04]]  # col 2: W[0]=1, W[2]=2, W[4]=3, W[6]=4

    results = await run_matmul(dut, A, wbytes)
    dut._log.info(f"dense results: {results}")
    check(dut, results, golden_matmul(A, wbytes), "dense")
    dut._log.info("dense mode test PASSED")


@cocotb.test()
async def test_dense_int8_mode(dut):
    """Native int8 dense mode (RUN with dense=1): each weight byte is a
    full int8 for one contraction step (K=4, half throughput), so
    off-the-shelf int8-quantized models map directly. Odd activation
    slots must be ignored — they hold garbage here to prove it.
    """
    start_clock(dut)
    await hw_reset(dut)

    # Real activations at even elements 0,2,4,6; garbage at odd elements
    A = [[3, -8, -5, 7, 2, -8, 6, 1],
         [-7, 5, 6, -8, -1, 7, -8, -8],
         [4, -3, -8, 6, 7, -2, 5, 3]]

    # Full-range int8 weights, including -128 and 127
    wbytes = [[0x80, 0x7F, 0xFF, 0x80],  # col 0: -128, 127, -1, -128
              [0x05, 0xFB, 0x40, 0x7F],  # col 1: 5, -5, 64, 127
              [0xC0, 0x2A, 0x93, 0xE5]]  # col 2: -64, 42, -109, -27

    results = await run_matmul(dut, A, wbytes, dense=1)
    dut._log.info(f"int8 dense results: {results}")
    check(dut, results, golden_dense_int8(A, wbytes), "int8-dense")

    # Same operands in sparse mode must interpret bytes as Int7+1
    # (mode is latched per RUN, not sticky)
    results_sparse = await run_matmul(dut, A, wbytes, dense=0)
    check(dut, results_sparse, golden_matmul(A, wbytes), "back-to-sparse")
    dut._log.info("int8 dense mode test PASSED")


@cocotb.test()
async def test_mxfp6_e2m3_dense(dut):
    """MXFP6 (E2M3) weights run element-exactly via the int8 dense path:
    chip integer results must equal the true (spec-formula, float) E2M3
    dot product times 8, bit-exactly — including the max-magnitude code
    (|60|), subnormals, and -0. Then the host-side E8M0 block scale must
    dequantize the exact partial sums with zero error."""
    start_clock(dut)
    await hw_reset(dut)

    # Every code must fit the Int7 container (the docs/info.md claim)
    for code in range(64):
        e2m3_to_int7(code)

    A = [[3, -8, -5, 7, 2, -8, 6, 1],
         [-7, 5, 6, -8, -1, 7, -8, -8],
         [4, -3, -8, 6, 7, -2, 5, 3]]

    # wcodes6[col][slot]: E2M3 field patterns {S, E[1:0], M[2:0]}
    wcodes6 = [[0x1F, 0x3F, 0x01, 0x21],   # +60, -60, +1/8 (subnormal), -1/8
               [0x00, 0x20, 0x08, 0x2F],   # +0, -0, +1, -1.875
               [0x18, 0x07, 0x33, 0x15]]   # +4, +7/8 (subnormal), -3, +3.25

    wbytes = [[e2m3_to_int7(c) & 0xFF for c in col] for col in wcodes6]
    results = await run_matmul(dut, A, wbytes, dense=1)

    for i in range(N):
        for c in range(N):
            true_dot = sum(A[i][2 * j] * e2m3_value(wcodes6[c][j])
                           for j in range(K // 2))
            assert results[i][c] == true_dot * 8, (
                f"C[{i}][{c}]: chip {results[i][c]} != 8 * E2M3 dot {true_dot}")
            # Host-side E8M0 dequant (scale 2^(X-127), X=130 -> 8) is exact
            assert (results[i][c] / 8.0) * 8.0 == true_dot * 8.0

    dut._log.info("MXFP6 E2M3 dense mode PASSED (element-exact)")


@cocotb.test()
async def test_mxfp6_e2m3_sparse(dut):
    """1:2-sparse E2M3: the same element-exact mapping through the Int7+1
    sparse path — E2M3 values as 7-bit payloads with the select bit
    placing them at k=2j or k=2j+1."""
    start_clock(dut)
    await hw_reset(dut)

    A = [[1, 2, 3, 4, 5, 6, 7, -8],
         [7, -8, -7, -6, -5, -4, -3, -2],
         [-3, -2, -1, 1, 2, 3, 4, 5]]

    # (select, E2M3 code) per slot — mixed positions, extremes included
    wsparse = [[(0, 0x1F), (1, 0x3F), (0, 0x01), (1, 0x18)],
               [(1, 0x08), (0, 0x28), (1, 0x00), (0, 0x0F)],
               [(0, 0x33), (1, 0x07), (0, 0x20), (1, 0x1B)]]

    wbytes = [[(sel << 7) | (e2m3_to_int7(c) & 0x7F) for sel, c in col]
              for col in wsparse]
    results = await run_matmul(dut, A, wbytes, dense=0)

    for i in range(N):
        for c in range(N):
            true_dot = sum(A[i][2 * j + sel] * e2m3_value(code)
                           for j, (sel, code) in enumerate(wsparse[c]))
            assert results[i][c] == true_dot * 8, (
                f"C[{i}][{c}]: chip {results[i][c]} != 8 * E2M3 dot {true_dot}")

    # The independent Int7+1 golden model must agree with the E2M3 view
    check(dut, results, golden_matmul(A, wbytes), "e2m3-vs-int7-golden")
    dut._log.info("MXFP6 E2M3 sparse mode PASSED (element-exact)")
