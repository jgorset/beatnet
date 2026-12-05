// Minimal zero-dependency WebAssembly kernel emitter for BeatNet's hot numerical loops:
// 1) Exact IEEE-754 Float64 radix-4 DIT Bluestein STFT (bit-identical to fft.js).
// 2) Contiguous-predecessor chain-compressed Viterbi DBN block advance.
// Uses WASM SIMD (f64x2) when supported by the host runtime, with scalar WASM 1.0 fallback.

const uleb = (n: number): number[] => {
    const out: number[] = [];
    do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; out.push(b); } while (n);
    return out;
};
const sleb = (n: number): number[] => {
    const out: number[] = [];
    let more = true;
    while (more) {
        let b = n & 0x7f; n >>= 7;
        if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) more = false;
        else b |= 0x80;
        out.push(b);
    }
    return out;
};
const section = (id: number, body: number[]) => [id, ...uleb(body.length), ...body];
const str = (s: string) => [...uleb(s.length), ...Array.from(s, c => c.charCodeAt(0))];
const f64Const = (v: number) => {
    const b = new ArrayBuffer(8);
    new DataView(b).setFloat64(0, v, true);
    return [0x44, ...new Uint8Array(b)];
};

const I32 = 0x7f, F64 = 0x7c, V128 = 0x7b;
const OP = {
    block: 0x02, loop: 0x03, if: 0x04, else: 0x05, end: 0x0b, br: 0x0c, br_if: 0x0d,
    local_get: 0x20, local_set: 0x21, local_tee: 0x22,
    i32_load: 0x28, i32_load8_u: 0x2d, i32_load16_u: 0x2f, f64_load: 0x2b,
    i32_store16: 0x3b, f32_store: 0x38, f64_store: 0x39,
    i32_const: 0x41,
    i32_lt_s: 0x48, i32_ge_s: 0x4e,
    f64_gt: 0x64,
    i32_add: 0x6a, i32_sub: 0x6b, i32_mul: 0x6c, i32_and: 0x71, i32_shl: 0x74,
    f64_neg: 0x9a, f64_sqrt: 0x9f, f64_add: 0xa0, f64_sub: 0xa1, f64_mul: 0xa2,
    f32_demote_f64: 0xb6,
};
const SIMD = {
    v128_load: [0xfd, 0x00, 3, 0],
    v128_store: [0xfd, 0x0b, 3, 0],
    f64x2_add: [0xfd, ...uleb(0xf0)],
    f64x2_sub: [0xfd, ...uleb(0xf1)],
    f64x2_mul: [0xfd, ...uleb(0xf2)],
};

const g = (i: number) => [OP.local_get, ...uleb(i)];
const s = (i: number) => [OP.local_set, ...uleb(i)];
const t = (i: number) => [OP.local_tee, ...uleb(i)];
const ld32 = (addr: number[], off = 0) => [...addr, OP.i32_load, 2, ...uleb(off)];
const ld16u = (addr: number[], off = 0) => [...addr, OP.i32_load16_u, 1, ...uleb(off)];
const ld8u = (addr: number[], off = 0) => [...addr, OP.i32_load8_u, 0, ...uleb(off)];
const ld64 = (addr: number[], off = 0) => [...addr, OP.f64_load, 3, ...uleb(off)];
const st64 = (addr: number[], val: number[], off = 0) => [...addr, ...val, OP.f64_store, 3, ...uleb(off)];
const st32f = (addr: number[], val: number[], off = 0) => [...addr, ...val, OP.f32_store, 2, ...uleb(off)];
const st16 = (addr: number[], val: number[], off = 0) => [...addr, ...val, OP.i32_store16, 1, ...uleb(off)];
const ld128 = (addr: number[], off = 0) => [...addr, 0xfd, 0x00, 3, ...uleb(off)];
const st128 = (addr: number[], val: number[], off = 0) => [...addr, ...val, 0xfd, 0x0b, 3, ...uleb(off)];
const idx8 = (ptr: number, idx: number) => [...g(ptr), ...g(idx), OP.i32_const, 3, OP.i32_shl, OP.i32_add];
const idx4 = (ptr: number, idx: number) => [...g(ptr), ...g(idx), OP.i32_const, 2, OP.i32_shl, OP.i32_add];
const idx2 = (ptr: number, idx: number) => [...g(ptr), ...g(idx), OP.i32_const, 1, OP.i32_shl, OP.i32_add];

function supportsSimd(): boolean {
    try {
        // Minimal valid SIMD module with a single v128.const
        const probe = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x02, 0x01, 0x00,
            0x0a, 0x17, 0x01, 0x15, 0x00, 0xfd, 0x0c,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x1a, 0x0b,
        ]);
        return typeof WebAssembly !== 'undefined' && WebAssembly.validate(probe);
    } catch { return false; }
}

// Emit radix4Stage(rePtr, imPtr, twPtr, n, len, q, isInv) using f64x2 SIMD (2 adjacent butterflies at a time!).
// twPtr stores 6 contiguous f64 arrays per stage in pairs: [tBr0,tBr1, tBi0,tBi1, tCr0,tCr1, tCi0,tCi1, tDr0,tDr1, tDi0,tDi1] (96 bytes per pair).
function emitRadix4StageSimd(): number[] {
    // Params: 0:rePtr, 1:imPtr, 2:twPtr, 3:n, 4:len, 5:q, 6:isInv
    // Locals i32 (9): 7:outOff, 8:i, 9:o, 10:A, 11:B, 12:C, 13:D, 14:q2, 15:q3
    // Locals v128 (24): 16:Ar, 17:Ai, 18:Br, 19:Bi, 20:Cr, 21:Ci, 22:Dr, 23:Di,
    //                   24:tR, 25:tI, 26:MBr, 27:MBi, 28:MCr, 29:MCi, 30:MDr, 31:MDi,
    //                   32:T0r, 33:T0i, 34:T1r, 35:T1i, 36:T2r, 37:T2i, 38:T3r, 39:T3i
    const twAddr = () => [...g(2), ...g(9), OP.i32_add];
    return [
        2, ...uleb(9), I32, ...uleb(24), V128,
        ...g(5), OP.i32_const, 1, OP.i32_shl, ...t(14),
        ...g(5), OP.i32_add, ...s(15),
        OP.i32_const, 0, ...s(7),
        OP.block, 0x40,
        OP.loop, 0x40,
            ...g(7), ...g(3), OP.i32_ge_s, OP.br_if, 1,
            OP.i32_const, 0, ...s(8),
            OP.i32_const, 0, ...s(9),
            OP.block, 0x40,
            OP.loop, 0x40,
                ...g(8), ...g(5), OP.i32_ge_s, OP.br_if, 1,
                ...g(7), ...g(8), OP.i32_add, ...t(10),
                ...g(5), OP.i32_add, ...s(11),
                ...g(10), ...g(14), OP.i32_add, ...s(12),
                ...g(10), ...g(15), OP.i32_add, ...s(13),

                ...ld128(idx8(0, 10)), ...s(16), ...ld128(idx8(1, 10)), ...s(17),
                ...ld128(idx8(0, 11)), ...s(18), ...ld128(idx8(1, 11)), ...s(19),
                ...ld128(idx8(0, 12)), ...s(20), ...ld128(idx8(1, 12)), ...s(21),
                ...ld128(idx8(0, 13)), ...s(22), ...ld128(idx8(1, 13)), ...s(23),

                ...ld128(twAddr(), 0), ...s(24), ...ld128(twAddr(), 16), ...s(25),
                ...g(18), ...g(24), ...SIMD.f64x2_mul, ...g(19), ...g(25), ...SIMD.f64x2_mul, ...SIMD.f64x2_sub, ...s(26),
                ...g(18), ...g(25), ...SIMD.f64x2_mul, ...g(19), ...g(24), ...SIMD.f64x2_mul, ...SIMD.f64x2_add, ...s(27),

                ...ld128(twAddr(), 32), ...s(24), ...ld128(twAddr(), 48), ...s(25),
                ...g(20), ...g(24), ...SIMD.f64x2_mul, ...g(21), ...g(25), ...SIMD.f64x2_mul, ...SIMD.f64x2_sub, ...s(28),
                ...g(20), ...g(25), ...SIMD.f64x2_mul, ...g(21), ...g(24), ...SIMD.f64x2_mul, ...SIMD.f64x2_add, ...s(29),

                ...ld128(twAddr(), 64), ...s(24), ...ld128(twAddr(), 80), ...s(25),
                ...g(22), ...g(24), ...SIMD.f64x2_mul, ...g(23), ...g(25), ...SIMD.f64x2_mul, ...SIMD.f64x2_sub, ...s(30),
                ...g(22), ...g(25), ...SIMD.f64x2_mul, ...g(23), ...g(24), ...SIMD.f64x2_mul, ...SIMD.f64x2_add, ...s(31),

                ...g(16), ...g(28), ...SIMD.f64x2_add, ...s(32),
                ...g(17), ...g(29), ...SIMD.f64x2_add, ...s(33),
                ...g(16), ...g(28), ...SIMD.f64x2_sub, ...s(34),
                ...g(17), ...g(29), ...SIMD.f64x2_sub, ...s(35),
                ...g(26), ...g(30), ...SIMD.f64x2_add, ...s(36),
                ...g(27), ...g(31), ...SIMD.f64x2_add, ...s(37),

                ...g(6), OP.if, 0x40,
                    ...g(30), ...g(26), ...SIMD.f64x2_sub, ...s(38),
                    ...g(31), ...g(27), ...SIMD.f64x2_sub, ...s(39),
                OP.else,
                    ...g(26), ...g(30), ...SIMD.f64x2_sub, ...s(38),
                    ...g(27), ...g(31), ...SIMD.f64x2_sub, ...s(39),
                OP.end,

                ...st128(idx8(0, 10), [...g(32), ...g(36), ...SIMD.f64x2_add]),
                ...st128(idx8(1, 10), [...g(33), ...g(37), ...SIMD.f64x2_add]),
                ...st128(idx8(0, 11), [...g(34), ...g(39), ...SIMD.f64x2_add]),
                ...st128(idx8(1, 11), [...g(35), ...g(38), ...SIMD.f64x2_sub]),
                ...st128(idx8(0, 12), [...g(32), ...g(36), ...SIMD.f64x2_sub]),
                ...st128(idx8(1, 12), [...g(33), ...g(37), ...SIMD.f64x2_sub]),
                ...st128(idx8(0, 13), [...g(34), ...g(39), ...SIMD.f64x2_sub]),
                ...st128(idx8(1, 13), [...g(35), ...g(38), ...SIMD.f64x2_add]),

                ...g(8), OP.i32_const, 2, OP.i32_add, ...s(8),
                ...g(9), OP.i32_const, ...sleb(96), OP.i32_add, ...s(9),
                OP.br, 0,
            OP.end, OP.end,
            ...g(7), ...g(4), OP.i32_add, ...s(7),
            OP.br, 0,
        OP.end, OP.end,
        OP.end,
    ];
}

// Scalar fallback for radix4Stage (identical semantics, 48-byte twiddle stride per i).
function emitRadix4StageScalar(): number[] {
    const twAddr = () => [...g(2), ...g(9), OP.i32_add];
    return [
        2, ...uleb(9), I32, ...uleb(24), F64,
        ...g(5), OP.i32_const, 1, OP.i32_shl, ...t(14),
        ...g(5), OP.i32_add, ...s(15),
        OP.i32_const, 0, ...s(7),
        OP.block, 0x40,
        OP.loop, 0x40,
            ...g(7), ...g(3), OP.i32_ge_s, OP.br_if, 1,
            OP.i32_const, 0, ...s(8),
            OP.i32_const, 0, ...s(9),
            OP.block, 0x40,
            OP.loop, 0x40,
                ...g(8), ...g(5), OP.i32_ge_s, OP.br_if, 1,
                ...g(7), ...g(8), OP.i32_add, ...t(10),
                ...g(5), OP.i32_add, ...s(11),
                ...g(10), ...g(14), OP.i32_add, ...s(12),
                ...g(10), ...g(15), OP.i32_add, ...s(13),

                ...ld64(idx8(0, 10)), ...s(16), ...ld64(idx8(1, 10)), ...s(17),
                ...ld64(idx8(0, 11)), ...s(18), ...ld64(idx8(1, 11)), ...s(19),
                ...ld64(idx8(0, 12)), ...s(20), ...ld64(idx8(1, 12)), ...s(21),
                ...ld64(idx8(0, 13)), ...s(22), ...ld64(idx8(1, 13)), ...s(23),

                ...ld64(twAddr(), 0), ...s(24), ...ld64(twAddr(), 8), ...s(25),
                ...g(18), ...g(24), OP.f64_mul, ...g(19), ...g(25), OP.f64_mul, OP.f64_sub, ...s(26),
                ...g(18), ...g(25), OP.f64_mul, ...g(19), ...g(24), OP.f64_mul, OP.f64_add, ...s(27),

                ...ld64(twAddr(), 16), ...s(24), ...ld64(twAddr(), 24), ...s(25),
                ...g(20), ...g(24), OP.f64_mul, ...g(21), ...g(25), OP.f64_mul, OP.f64_sub, ...s(28),
                ...g(20), ...g(25), OP.f64_mul, ...g(21), ...g(24), OP.f64_mul, OP.f64_add, ...s(29),

                ...ld64(twAddr(), 32), ...s(24), ...ld64(twAddr(), 40), ...s(25),
                ...g(22), ...g(24), OP.f64_mul, ...g(23), ...g(25), OP.f64_mul, OP.f64_sub, ...s(30),
                ...g(22), ...g(25), OP.f64_mul, ...g(23), ...g(24), OP.f64_mul, OP.f64_add, ...s(31),

                ...g(16), ...g(28), OP.f64_add, ...s(32),
                ...g(17), ...g(29), OP.f64_add, ...s(33),
                ...g(16), ...g(28), OP.f64_sub, ...s(34),
                ...g(17), ...g(29), OP.f64_sub, ...s(35),
                ...g(26), ...g(30), OP.f64_add, ...s(36),
                ...g(27), ...g(31), OP.f64_add, ...s(37),

                ...g(6), OP.if, 0x40,
                    ...g(30), ...g(26), OP.f64_sub, ...s(38),
                    ...g(31), ...g(27), OP.f64_sub, ...s(39),
                OP.else,
                    ...g(26), ...g(30), OP.f64_sub, ...s(38),
                    ...g(27), ...g(31), OP.f64_sub, ...s(39),
                OP.end,

                ...st64(idx8(0, 10), [...g(32), ...g(36), OP.f64_add]),
                ...st64(idx8(1, 10), [...g(33), ...g(37), OP.f64_add]),
                ...st64(idx8(0, 11), [...g(34), ...g(39), OP.f64_add]),
                ...st64(idx8(1, 11), [...g(35), ...g(38), OP.f64_sub]),
                ...st64(idx8(0, 12), [...g(32), ...g(36), OP.f64_sub]),
                ...st64(idx8(1, 12), [...g(33), ...g(37), OP.f64_sub]),
                ...st64(idx8(0, 13), [...g(34), ...g(39), OP.f64_sub]),
                ...st64(idx8(1, 13), [...g(35), ...g(38), OP.f64_add]),

                ...g(8), OP.i32_const, 1, OP.i32_add, ...s(8),
                ...g(9), OP.i32_const, ...sleb(48), OP.i32_add, ...s(9),
                OP.br, 0,
            OP.end, OP.end,
            ...g(7), ...g(4), OP.i32_add, ...s(7),
            OP.br, 0,
        OP.end, OP.end,
        OP.end,
    ];
}

// Function 1: bluesteinRun(rePtr, imPtr, inRePtr, inImPtr, specRePtr, specImPtr, bitrevPtr,
//                          twFwdBasePtr, twInvBasePtr, lastInvTwPtr, magOutPtr, outLen)
// Fixed n = 4096, quarter = 1024, stage twiddle tables laid out sequentially (q = 4, 16, 64, 256, 1024).
function emitBluestein4096(simd: boolean): number[] {
    // Params (12 i32):
    // 0:re, 1:im, 2:inRe, 3:inIm, 4:specRe, 5:specIm, 6:bitrev,
    // 7:twFwdBase, 8:twInvBase, 9:lastInvTw, 10:magOut, 11:outLen
    // Locals: i32 (7): 12:i, 13:off, 14:outOff, 15:twOff, 16:q, 17:o, 18:bIdx
    //         f64 (16): 19:Ar, 20:Ai, 21:Br, 22:Bi, 23:Cr, 24:Ci, 25:Dr, 26:Di,
    //                   27:T0r, 28:T0i, 29:T1r, 30:T1i, 31:T2r, 32:T2i, 33:T3r, 34:T3i
    const n = 4096, q0 = 1024, half = 2048, threeQ = 3072;
    const stridePerStage = (q: number) => (simd ? (q >>> 1) * 96 : q * 48);
    const callStage = (twBaseParam: number, twByteOffset: number, q: number, isInv: number) => [
        ...g(0), ...g(1),
        ...g(twBaseParam), OP.i32_const, ...sleb(twByteOffset), OP.i32_add,
        OP.i32_const, ...sleb(n),
        OP.i32_const, ...sleb(q << 2),
        OP.i32_const, ...sleb(q),
        OP.i32_const, isInv,
        0x10, 0, // call func 0 (radix4Stage)
    ];

    const off4 = 0;
    const off16 = off4 + stridePerStage(4);
    const off64 = off16 + stridePerStage(16);
    const off256 = off64 + stridePerStage(64);
    const off1024 = off256 + stridePerStage(256);

    const lastTwAddr = () => [...g(9), ...g(17), OP.i32_add];

    return [
        2, ...uleb(7), I32, ...uleb(16), F64,
        // 1. Forward stages 1..5 (re, im already hold stage-0 forward output)
        ...callStage(7, off4, 4, 0),
        ...callStage(7, off16, 16, 0),
        ...callStage(7, off64, 64, 0),
        ...callStage(7, off256, 256, 0),
        ...callStage(7, off1024, 1024, 0),

        // 2. Pointwise complex multiply: in = re * spec
        OP.i32_const, 0, ...s(12),
        OP.block, 0x40,
        OP.loop, 0x40,
            ...g(12), OP.i32_const, ...sleb(n), OP.i32_ge_s, OP.br_if, 1,
            ...ld64(idx8(0, 12)), ...s(19),
            ...ld64(idx8(1, 12)), ...s(20),
            ...ld64(idx8(4, 12)), ...s(21),
            ...ld64(idx8(5, 12)), ...s(22),
            ...st64(idx8(2, 12), [...g(19), ...g(21), OP.f64_mul, ...g(20), ...g(22), OP.f64_mul, OP.f64_sub]),
            ...st64(idx8(3, 12), [...g(19), ...g(22), OP.f64_mul, ...g(20), ...g(21), OP.f64_mul, OP.f64_add]),
            ...g(12), OP.i32_const, 1, OP.i32_add, ...s(12),
            OP.br, 0,
        OP.end, OP.end,

        // 3. Stage 0 of inverse FFT (inv = -1) from (inRe, inIm) -> (re, im)
        OP.i32_const, 0, ...s(12),
        OP.i32_const, 0, ...s(14),
        OP.block, 0x40,
        OP.loop, 0x40,
            ...g(12), OP.i32_const, ...sleb(q0), OP.i32_ge_s, OP.br_if, 1,
            ...ld32(idx4(6, 12)), ...s(13),
            ...ld64(idx8(2, 13), 0), ...s(19), ...ld64(idx8(3, 13), 0), ...s(20),
            ...ld64(idx8(2, 13), q0 * 8), ...s(21), ...ld64(idx8(3, 13), q0 * 8), ...s(22),
            ...ld64(idx8(2, 13), half * 8), ...s(23), ...ld64(idx8(3, 13), half * 8), ...s(24),
            ...ld64(idx8(2, 13), threeQ * 8), ...s(25), ...ld64(idx8(3, 13), threeQ * 8), ...s(26),

            ...g(19), ...g(23), OP.f64_add, ...s(27),
            ...g(20), ...g(24), OP.f64_add, ...s(28),
            ...g(19), ...g(23), OP.f64_sub, ...s(29),
            ...g(20), ...g(24), OP.f64_sub, ...s(30),
            ...g(21), ...g(25), OP.f64_add, ...s(31),
            ...g(22), ...g(26), OP.f64_add, ...s(32),
            ...g(25), ...g(21), OP.f64_sub, ...s(33),
            ...g(26), ...g(22), OP.f64_sub, ...s(34),

            ...st64(idx8(0, 14), [...g(27), ...g(31), OP.f64_add], 0),
            ...st64(idx8(1, 14), [...g(28), ...g(32), OP.f64_add], 0),
            ...st64(idx8(0, 14), [...g(29), ...g(34), OP.f64_add], 8),
            ...st64(idx8(1, 14), [...g(30), ...g(33), OP.f64_sub], 8),
            ...st64(idx8(0, 14), [...g(27), ...g(31), OP.f64_sub], 16),
            ...st64(idx8(1, 14), [...g(28), ...g(32), OP.f64_sub], 16),
            ...st64(idx8(0, 14), [...g(29), ...g(34), OP.f64_sub], 24),
            ...st64(idx8(1, 14), [...g(30), ...g(33), OP.f64_add], 24),

            ...g(12), OP.i32_const, 1, OP.i32_add, ...s(12),
            ...g(14), OP.i32_const, 4, OP.i32_add, ...s(14),
            OP.br, 0,
        OP.end, OP.end,

        // 4. Inverse stages 1..4 (q = 4, 16, 64, 256)
        ...callStage(8, off4, 4, 1),
        ...callStage(8, off16, 16, 1),
        ...callStage(8, off64, 64, 1),
        ...callStage(8, off256, 256, 1),

        // 5. Truncated final inverse stage (q = 1024, only bins 0..outLen-1 <= 1024) + magnitude -> f32
        // lastInvTw stores scalar 48-byte entries [tBr, tBi, tCr, tCi, tDr, tDi] for i = 0..1023
        OP.i32_const, 0, ...s(12),
        OP.i32_const, 0, ...s(17),
        OP.block, 0x40,
        OP.loop, 0x40,
            ...g(12), ...g(11), OP.i32_ge_s, OP.br_if, 1,
            ...ld64(idx8(0, 12), 0), ...s(19), ...ld64(idx8(1, 12), 0), ...s(20),
            ...ld64(idx8(0, 12), q0 * 8), ...s(21), ...ld64(idx8(1, 12), q0 * 8), ...s(22),
            ...ld64(idx8(0, 12), half * 8), ...s(23), ...ld64(idx8(1, 12), half * 8), ...s(24),
            ...ld64(idx8(0, 12), threeQ * 8), ...s(25), ...ld64(idx8(1, 12), threeQ * 8), ...s(26),

            // MBr, MBi -> 27, 28
            ...ld64(lastTwAddr(), 0), ...s(33), ...ld64(lastTwAddr(), 8), ...s(34),
            ...g(21), ...g(33), OP.f64_mul, ...g(22), ...g(34), OP.f64_mul, OP.f64_sub, ...s(27),
            ...g(21), ...g(34), OP.f64_mul, ...g(22), ...g(33), OP.f64_mul, OP.f64_add, ...s(28),
            // MCr, MCi -> 29, 30
            ...ld64(lastTwAddr(), 16), ...s(33), ...ld64(lastTwAddr(), 24), ...s(34),
            ...g(23), ...g(33), OP.f64_mul, ...g(24), ...g(34), OP.f64_mul, OP.f64_sub, ...s(29),
            ...g(23), ...g(34), OP.f64_mul, ...g(24), ...g(33), OP.f64_mul, OP.f64_add, ...s(30),
            // MDr, MDi -> 31, 32
            ...ld64(lastTwAddr(), 32), ...s(33), ...ld64(lastTwAddr(), 40), ...s(34),
            ...g(25), ...g(33), OP.f64_mul, ...g(26), ...g(34), OP.f64_mul, OP.f64_sub, ...s(31),
            ...g(25), ...g(34), OP.f64_mul, ...g(26), ...g(33), OP.f64_mul, OP.f64_add, ...s(32),

            // FAr = ((Ar + MCr) + (MBr + MDr)) * (1/4096) -> 33; FAi -> 34
            ...g(19), ...g(29), OP.f64_add, ...g(27), ...g(31), OP.f64_add, OP.f64_add, ...f64Const(1 / n), OP.f64_mul, ...s(33),
            ...g(20), ...g(30), OP.f64_add, ...g(28), ...g(32), OP.f64_add, OP.f64_add, ...f64Const(1 / n), OP.f64_mul, ...s(34),
            // magOut[i] = f32(sqrt(FAr*FAr + FAi*FAi))
            ...st32f(idx4(10, 12), [
                ...g(33), ...g(33), OP.f64_mul, ...g(34), ...g(34), OP.f64_mul, OP.f64_add, OP.f64_sqrt, OP.f32_demote_f64,
            ]),

            ...g(12), OP.i32_const, 1, OP.i32_add, ...s(12),
            ...g(17), OP.i32_const, ...sleb(48), OP.i32_add, ...s(17),
            OP.br, 0,
        OP.end, OP.end,
        OP.end,
    ];
}

// Function 2: dbnRunBlock(tStart, tStop, numChains, ringMask, predPtrs, predStart, predCount,
//                         predLogTrans, lens, chainBonusIdx, frameBonuses, bonusStride, ring, tailScores, tracePtr)
// Runs [tStart, tStop) of contiguous-predecessor chain-compressed Viterbi DBN.
// If tracePtr >= 0, writes u16 predecessor chain indices to tracePtr[(t - tStart) * numChains + c].
function emitDbnRunBlock(): number[] {
    // Params (15 i32):
    // 0:tStart, 1:tStop, 2:numChains, 3:ringMask, 4:predPtrs, 5:predStart, 6:predCount,
    // 7:predLogTrans, 8:lens, 9:chainBonusIdx, 10:frameBonuses, 11:bonusStride, 12:ring, 13:tailScores, 14:tracePtr
    // Locals i32 (10): 15:t, 16:c, 17:writeBase, 18:p, 19:pEnd, 20:pc, 21:pred, 22:bonusBase, 23:traceBase, 24:slot
    // Locals f64 (2):  25:best, 26:cand
    return [
        2, ...uleb(10), I32, ...uleb(2), F64,
        ...g(0), ...s(15),
        OP.block, 0x40,
        OP.loop, 0x40,
            ...g(15), ...g(1), OP.i32_ge_s, OP.br_if, 1,
            // writeBase = (t & ringMask) * numChains
            ...g(15), ...g(3), OP.i32_and, ...g(2), OP.i32_mul, ...s(17),
            // bonusBase = (t - tStart) * bonusStride
            ...g(15), ...g(0), OP.i32_sub, ...g(11), OP.i32_mul, ...s(22),
            // traceBase = (t - tStart) * numChains
            ...g(15), ...g(0), OP.i32_sub, ...g(2), OP.i32_mul, ...s(23),

            // 1. Gather tailScores[c] = ring[((t - lens[c]) & ringMask) * numChains + c]
            OP.i32_const, 0, ...s(16),
            OP.block, 0x40,
            OP.loop, 0x40,
                ...g(16), ...g(2), OP.i32_ge_s, OP.br_if, 1,
                ...g(15), ...ld16u(idx2(8, 16)), OP.i32_sub, ...g(3), OP.i32_and, ...g(2), OP.i32_mul, ...g(16), OP.i32_add, ...s(24),
                ...st64(idx8(13, 16), ld64(idx8(12, 24))),
                ...g(16), OP.i32_const, 1, OP.i32_add, ...s(16),
                OP.br, 0,
            OP.end, OP.end,

            // 2. For each chain head c = 0..numChains-1, find max over contiguous preds
            OP.i32_const, 0, ...s(16),
            ...g(14), OP.i32_const, 0, OP.i32_ge_s, OP.if, 0x40,
                // Trace-enabled loop
                OP.block, 0x40,
                OP.loop, 0x40,
                    ...g(16), ...g(2), OP.i32_ge_s, OP.br_if, 1,
                    ...f64Const(-Infinity), ...s(25),
                    OP.i32_const, 0, ...s(21),
                    ...ld32(idx4(4, 16)), ...t(18),
                    ...ld16u(idx2(6, 16)), OP.i32_add, ...s(19),
                    ...ld16u(idx2(5, 16)), ...s(20),
                    OP.block, 0x40,
                    OP.loop, 0x40,
                        ...g(18), ...g(19), OP.i32_ge_s, OP.br_if, 1,
                        ...ld64(idx8(13, 20)), ...ld64(idx8(7, 18)), OP.f64_add, ...t(26),
                        ...g(25), OP.f64_gt, OP.if, 0x40,
                            ...g(26), ...s(25),
                            ...g(20), ...s(21),
                        OP.end,
                        ...g(18), OP.i32_const, 1, OP.i32_add, ...s(18),
                        ...g(20), OP.i32_const, 1, OP.i32_add, ...s(20),
                        OP.br, 0,
                    OP.end, OP.end,
                    // ring[writeBase + c] = best + frameBonuses[bonusBase + chainBonusIdx[c]]
                    ...g(17), ...g(16), OP.i32_add, ...s(24),
                    ...st64(idx8(12, 24), [
                        ...g(25),
                        ...ld64([...g(10), ...g(22), ...ld8u([...g(9), ...g(16), OP.i32_add]), OP.i32_add, OP.i32_const, 3, OP.i32_shl, OP.i32_add]),
                        OP.f64_add,
                    ]),
                    ...g(23), ...g(16), OP.i32_add, ...s(24),
                    ...st16(idx2(14, 24), g(21)),
                    ...g(16), OP.i32_const, 1, OP.i32_add, ...s(16),
                    OP.br, 0,
                OP.end, OP.end,
            OP.else,
                // Forward-only loop (no trace writes)
                OP.block, 0x40,
                OP.loop, 0x40,
                    ...g(16), ...g(2), OP.i32_ge_s, OP.br_if, 1,
                    ...f64Const(-Infinity), ...s(25),
                    ...ld32(idx4(4, 16)), ...t(18),
                    ...ld16u(idx2(6, 16)), OP.i32_add, ...s(19),
                    ...ld16u(idx2(5, 16)), ...s(20),
                    OP.block, 0x40,
                    OP.loop, 0x40,
                        ...g(18), ...g(19), OP.i32_ge_s, OP.br_if, 1,
                        ...ld64(idx8(13, 20)), ...ld64(idx8(7, 18)), OP.f64_add, ...t(26),
                        ...g(25), OP.f64_gt, OP.if, 0x40,
                            ...g(26), ...s(25),
                        OP.end,
                        ...g(18), OP.i32_const, 1, OP.i32_add, ...s(18),
                        ...g(20), OP.i32_const, 1, OP.i32_add, ...s(20),
                        OP.br, 0,
                    OP.end, OP.end,
                    ...g(17), ...g(16), OP.i32_add, ...s(24),
                    ...st64(idx8(12, 24), [
                        ...g(25),
                        ...ld64([...g(10), ...g(22), ...ld8u([...g(9), ...g(16), OP.i32_add]), OP.i32_add, OP.i32_const, 3, OP.i32_shl, OP.i32_add]),
                        OP.f64_add,
                    ]),
                    ...g(16), OP.i32_const, 1, OP.i32_add, ...s(16),
                    OP.br, 0,
                OP.end, OP.end,
            OP.end,

            ...g(15), OP.i32_const, 1, OP.i32_add, ...s(15),
            OP.br, 0,
        OP.end, OP.end,
        OP.end,
    ];
}

export type BeatNetWasm = {
    simd: boolean;
    mem: WebAssembly.Memory;
    bluestein4096: (
        re: number, im: number, inRe: number, inIm: number, specRe: number, specIm: number, bitrev: number,
        twFwdBase: number, twInvBase: number, lastInvTw: number, magOut: number, outLen: number,
    ) => void;
    dbnRunBlock: (
        tStart: number, tStop: number, numChains: number, ringMask: number,
        predPtrs: number, predStart: number, predCount: number, predLogTrans: number,
        lens: number, chainBonusIdx: number, frameBonuses: number, bonusStride: number,
        ring: number, tailScores: number, tracePtr: number,
    ) => void;
};

let cachedWasm: BeatNetWasm | null | undefined;

export function getBeatNetWasm(): BeatNetWasm | null {
    if (cachedWasm !== undefined) return cachedWasm;
    try {
        if (typeof WebAssembly === 'undefined') { cachedWasm = null; return null; }
        const simd = supportsSimd();
        const f0 = simd ? emitRadix4StageSimd() : emitRadix4StageScalar();
        const f1 = emitBluestein4096(simd);
        const f2 = emitDbnRunBlock();

        const typeSec = section(1, [
            3,
            0x60, 7, I32, I32, I32, I32, I32, I32, I32, 0,
            0x60, 12, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, 0,
            0x60, 15, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, 0,
        ]);
        const funcSec = section(3, [3, 0, 1, 2]);
        // 32 pages = 2 MB linear memory (plenty for both FFT tables and DBN working blocks)
        const memSec = section(5, [1, 0, ...uleb(32)]);
        const expSec = section(7, [
            3,
            ...str('mem'), 2, 0,
            ...str('bluestein4096'), 0, 1,
            ...str('dbnRunBlock'), 0, 2,
        ]);
        const codeSec = section(10, [
            3,
            ...uleb(f0.length), ...f0,
            ...uleb(f1.length), ...f1,
            ...uleb(f2.length), ...f2,
        ]);
        const bytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            ...typeSec, ...funcSec, ...memSec, ...expSec, ...codeSec,
        ]);
        const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes));
        const exp = instance.exports as unknown as Omit<BeatNetWasm, 'simd'>;
        cachedWasm = { simd, mem: exp.mem, bluestein4096: exp.bluestein4096, dbnRunBlock: exp.dbnRunBlock };
        return cachedWasm;
    } catch {
        cachedWasm = null;
        return null;
    }
}
