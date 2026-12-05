import preprocessing from './preprocessing.json' with { type: 'json' };
import FFT from 'fft.js';
import { getBeatNetWasm } from './wasm.js';

// Exact radix-4 DIT Bluestein plan matching fft.js's butterfly order and twiddle table bit-for-bit,
// specialized with contiguous stage twiddles, branchless zero-skipping in stage 0, and truncated final inverse stage.
function createBluesteinRadix4Plan(size: number) {
    const n = 2 ** Math.ceil(Math.log2(2 * size - 1));
    const csize = n << 1;
    let power = 0;
    for (let t = 1; n > t; t <<= 1) power++;
    const width = power - 1;
    const initStep = 1 << width;

    const table = new Float64Array(n * 2);
    for (let i = 0; i < table.length; i += 2) {
        const angle = Math.PI * i / n;
        table[i] = Math.cos(angle);
        table[i + 1] = -Math.sin(angle);
    }

    const bitrevLen = 1 << width;
    const bitrevC = new Int32Array(bitrevLen);
    for (let j = 0; j < bitrevLen; j++) {
        let rev = 0;
        for (let shift = 0; shift < width; shift += 2) {
            rev |= ((j >>> shift) & 3) << (width - shift - 2);
        }
        bitrevC[j] = rev >>> 1;
    }

    const quarter = n >>> 2;
    const half = quarter << 1;
    const threeQuarter = quarter + half;
    const tail = size - quarter;

    // Pre-split stage-0 forward indices into two contiguous branchless lists:
    // both (off < tail: two non-zero inputs A and B) and single (off >= tail: only A).
    let bothCount = 0;
    for (let t = 0; t < bitrevLen; t++) if (bitrevC[t] < tail) bothCount++;
    const bothOff = new Int32Array(bothCount);
    const bothOut = new Int32Array(bothCount);
    const singleOff = new Int32Array(bitrevLen - bothCount);
    const singleOut = new Int32Array(bitrevLen - bothCount);
    for (let t = 0, bi = 0, si = 0; t < bitrevLen; t++) {
        const off = bitrevC[t];
        if (off < tail) { bothOff[bi] = off; bothOut[bi] = t << 2; bi++; }
        else { singleOff[si] = off; singleOut[si] = t << 2; si++; }
    }

    // Pre-pack stage-local contiguous twiddles for every butterfly stage (exact values from `table`).
    type StageTwiddles = { len: number; q: number; fwd: Float64Array; inv: Float64Array };
    const stages: StageTwiddles[] = [];
    for (let step = initStep >>> 2, q = 4; step >= 2; step >>>= 2, q <<= 2) {
        const len = q << 2;
        const fwd = new Float64Array(q * 6);
        const inv = new Float64Array(q * 6);
        for (let i = 0, k = 0; i < q; i++, k += step) {
            const k2 = k << 1, k3 = k2 + k;
            const o = i * 6;
            fwd[o] = table[k]; fwd[o + 1] = table[k + 1];
            fwd[o + 2] = table[k2]; fwd[o + 3] = table[k2 + 1];
            fwd[o + 4] = table[k3]; fwd[o + 5] = table[k3 + 1];
            inv[o] = table[k]; inv[o + 1] = -table[k + 1];
            inv[o + 2] = table[k2]; inv[o + 3] = -table[k2 + 1];
            inv[o + 4] = table[k3]; inv[o + 5] = -table[k3 + 1];
        }
        stages.push({ len, q, fwd, inv });
    }

    const re = new Float64Array(n);
    const im = new Float64Array(n);
    const inRe = new Float64Array(n);
    const inIm = new Float64Array(n);
    const chRe = new Float64Array(size);
    const chIm = new Float64Array(size);

    const runForwardStages = (outRe: Float64Array, outIm: Float64Array) => {
        for (let s = 0; s < stages.length; s++) {
            const { len, q, fwd } = stages[s];
            const q2 = q << 1, q3 = q + q2;
            for (let outOff = 0; outOff < n; outOff += len) {
                // i = 0: all twiddles are (1, 0)
                {
                    const B = outOff + q, C = outOff + q2, D = outOff + q3;
                    const Ar = outRe[outOff], Ai = outIm[outOff];
                    const Br = outRe[B], Bi = outIm[B];
                    const Cr = outRe[C], Ci = outIm[C];
                    const Dr = outRe[D], Di = outIm[D];
                    const T0r = Ar + Cr, T0i = Ai + Ci, T1r = Ar - Cr, T1i = Ai - Ci;
                    const T2r = Br + Dr, T2i = Bi + Di, T3r = Br - Dr, T3i = Bi - Di;
                    outRe[outOff] = T0r + T2r; outIm[outOff] = T0i + T2i;
                    outRe[B] = T1r + T3i; outIm[B] = T1i - T3r;
                    outRe[C] = T0r - T2r; outIm[C] = T0i - T2i;
                    outRe[D] = T1r - T3i; outIm[D] = T1i + T3r;
                }
                for (let i = 1, o = 6; i < q; i++, o += 6) {
                    const A = outOff + i, B = A + q, C = A + q2, D = A + q3;
                    const Ar = outRe[A], Ai = outIm[A];
                    const Br = outRe[B], Bi = outIm[B];
                    const Cr = outRe[C], Ci = outIm[C];
                    const Dr = outRe[D], Di = outIm[D];

                    const tBr = fwd[o], tBi = fwd[o + 1];
                    const MBr = Br * tBr - Bi * tBi, MBi = Br * tBi + Bi * tBr;
                    const tCr = fwd[o + 2], tCi = fwd[o + 3];
                    const MCr = Cr * tCr - Ci * tCi, MCi = Cr * tCi + Ci * tCr;
                    const tDr = fwd[o + 4], tDi = fwd[o + 5];
                    const MDr = Dr * tDr - Di * tDi, MDi = Dr * tDi + Di * tDr;

                    const T0r = Ar + MCr, T0i = Ai + MCi;
                    const T1r = Ar - MCr, T1i = Ai - MCi;
                    const T2r = MBr + MDr, T2i = MBi + MDi;
                    const T3r = MBr - MDr, T3i = MBi - MDi;

                    outRe[A] = T0r + T2r; outIm[A] = T0i + T2i;
                    outRe[B] = T1r + T3i; outIm[B] = T1i - T3r;
                    outRe[C] = T0r - T2r; outIm[C] = T0i - T2i;
                    outRe[D] = T1r - T3i; outIm[D] = T1i + T3r;
                }
            }
        }
    };

    const chirpCos = new Float64Array(size);
    const chirpSin = new Float64Array(size);
    const kernelRe = new Float64Array(n);
    const kernelIm = new Float64Array(n);
    for (let i = 0; i < size; i++) {
        const angle = Math.PI * ((i * i) % (2 * size)) / size;
        const c = Math.cos(angle), s = Math.sin(angle);
        chirpCos[i] = c; chirpSin[i] = s;
        kernelRe[i] = c; kernelIm[i] = s;
        if (i) { kernelRe[n - i] = c; kernelIm[n - i] = s; }
    }
    const specRe = new Float64Array(n);
    const specIm = new Float64Array(n);
    for (let t = 0, outOff = 0; t < bitrevLen; t++, outOff += 4) {
        const off = bitrevC[t];
        const Ar = kernelRe[off], Ai = kernelIm[off];
        const Br = kernelRe[off + quarter], Bi = kernelIm[off + quarter];
        const Cr = kernelRe[off + half], Ci = kernelIm[off + half];
        const Dr = kernelRe[off + threeQuarter], Di = kernelIm[off + threeQuarter];
        const T0r = Ar + Cr, T0i = Ai + Ci, T1r = Ar - Cr, T1i = Ai - Ci;
        const T2r = Br + Dr, T2i = Bi + Di, T3r = Br - Dr, T3i = Bi - Di;
        specRe[outOff] = T0r + T2r; specIm[outOff] = T0i + T2i;
        specRe[outOff + 1] = T1r + T3i; specIm[outOff + 1] = T1i - T3r;
        specRe[outOff + 2] = T0r - T2r; specIm[outOff + 2] = T0i - T2i;
        specRe[outOff + 3] = T1r - T3i; specIm[outOff + 3] = T1i + T3r;
    }
    runForwardStages(specRe, specIm);

    const invN = 1 / n;
    const lastStageInv = stages[stages.length - 1].inv;

    // Optional WASM SIMD/scalar accelerator for the n = 4096 production Bluestein transform.
    // Arena layout in WASM memory (bytes 0..~420 KB, 16-byte aligned for v128):
    const wasm = n === 4096 ? getBeatNetWasm() : null;
    if (wasm) {
        const align16 = (x: number) => (x + 15) & ~15;
        let ptr = 0;
        const alloc = (bytes: number) => { const p = align16(ptr); ptr = p + bytes; return p; };
        const rePtr = alloc(n * 8);
        const imPtr = alloc(n * 8);
        const inRePtr = alloc(n * 8);
        const inImPtr = alloc(n * 8);
        const specRePtr = alloc(n * 8);
        const specImPtr = alloc(n * 8);
        const bitrevPtr = alloc(bitrevLen * 4);
        const stageStride = (q: number) => (wasm.simd ? (q >>> 1) * 96 : q * 48);
        const totalTwBytes = stageStride(4) + stageStride(16) + stageStride(64) + stageStride(256) + stageStride(1024);
        const twFwdPtr = alloc(totalTwBytes);
        const twInvPtr = alloc(totalTwBytes);
        const lastInvTwPtr = alloc(1024 * 48);
        const magOutPtr = alloc(1024 * 4);

        const buf = wasm.mem.buffer;
        const wRe = new Float64Array(buf, rePtr, n);
        const wIm = new Float64Array(buf, imPtr, n);
        new Float64Array(buf, specRePtr, n).set(specRe);
        new Float64Array(buf, specImPtr, n).set(specIm);
        new Int32Array(buf, bitrevPtr, bitrevLen).set(bitrevC);
        new Float64Array(buf, lastInvTwPtr, 1024 * 6).set(lastStageInv);

        // Pack stage twiddles in either SIMD pair layout [tBr0,tBr1, tBi0,tBi1, ...] or scalar layout.
        const packTwiddles = (src: Float64Array, q: number, dstPtr: number) => {
            const dst = new Float64Array(buf, dstPtr, q * 6);
            if (!wasm.simd) { dst.set(src); return; }
            for (let i = 0, out = 0; i < q; i += 2, out += 12) {
                const a = i * 6, b = (i + 1) * 6;
                dst[out] = src[a]; dst[out + 1] = src[b];
                dst[out + 2] = src[a + 1]; dst[out + 3] = src[b + 1];
                dst[out + 4] = src[a + 2]; dst[out + 5] = src[b + 2];
                dst[out + 6] = src[a + 3]; dst[out + 7] = src[b + 3];
                dst[out + 8] = src[a + 4]; dst[out + 9] = src[b + 4];
                dst[out + 10] = src[a + 5]; dst[out + 11] = src[b + 5];
            }
        };
        let fOff = twFwdPtr, iOff = twInvPtr;
        for (let s = 0; s < stages.length; s++) {
            const st = stages[s];
            packTwiddles(st.fwd, st.q, fOff);
            packTwiddles(st.inv, st.q, iOff);
            const bytes = stageStride(st.q);
            fOff += bytes; iOff += bytes;
        }
        const wMagOut = new Float32Array(buf, magOutPtr, 1024);

        return {
            transformSingle(samples: Float64Array, result: Float32Array) {
                const outLen = result.length;
                if (outLen > quarter) {
                    // Fallback to JS for full-length output > 1024 bins (unused in production)
                    for (let i = 0; i < size; i++) { const s = samples[i]; chRe[i] = s * chirpCos[i]; chIm[i] = -s * chirpSin[i]; }
                    for (let idx = 0; idx < bothCount; idx++) {
                        const off = bothOff[idx], outOff = bothOut[idx], off1 = off + quarter;
                        const Ar = chRe[off], Ai = chIm[off], Br = chRe[off1], Bi = chIm[off1];
                        re[outOff] = Ar + Br; im[outOff] = Ai + Bi;
                        re[outOff + 1] = Ar + Bi; im[outOff + 1] = Ai - Br;
                        re[outOff + 2] = Ar - Br; im[outOff + 2] = Ai - Bi;
                        re[outOff + 3] = Ar - Bi; im[outOff + 3] = Ai + Br;
                    }
                    for (let idx = 0, sLen = singleOff.length; idx < sLen; idx++) {
                        const off = singleOff[idx], outOff = singleOut[idx];
                        const Ar = chRe[off], Ai = chIm[off];
                        re[outOff] = Ar; im[outOff] = Ai; re[outOff + 1] = Ar; im[outOff + 1] = Ai;
                        re[outOff + 2] = Ar; im[outOff + 2] = Ai; re[outOff + 3] = Ar; im[outOff + 3] = Ai;
                    }
                    runForwardStages(re, im);
                    for (let i = 0; i < n; i++) { const rr = re[i], ri = im[i], sr = specRe[i], si = specIm[i]; inRe[i] = rr * sr - ri * si; inIm[i] = rr * si + ri * sr; }
                    for (let t = 0, outOff = 0; t < bitrevLen; t++, outOff += 4) {
                        const off = bitrevC[t];
                        const Ar = inRe[off], Ai = inIm[off], Br = inRe[off + quarter], Bi = inIm[off + quarter];
                        const Cr = inRe[off + half], Ci = inIm[off + half], Dr = inRe[off + threeQuarter], Di = inIm[off + threeQuarter];
                        const T0r = Ar + Cr, T0i = Ai + Ci, T1r = Ar - Cr, T1i = Ai - Ci;
                        const T2r = Br + Dr, T2i = Bi + Di, T3r = Dr - Br, T3i = Di - Bi;
                        re[outOff] = T0r + T2r; im[outOff] = T0i + T2i; re[outOff + 1] = T1r + T3i; im[outOff + 1] = T1i - T3r;
                        re[outOff + 2] = T0r - T2r; im[outOff + 2] = T0i - T2i; re[outOff + 3] = T1r - T3i; im[outOff + 3] = T1i + T3r;
                    }
                    for (let s = 0; s < stages.length; s++) {
                        const { len, q, inv } = stages[s];
                        const q2 = q << 1, q3 = q + q2;
                        for (let outOff = 0; outOff < n; outOff += len) {
                            for (let i = 0, o = 0; i < q; i++, o += 6) {
                                const A = outOff + i, B = A + q, C = A + q2, D = A + q3;
                                const Ar = re[A], Ai = im[A], Br = re[B], Bi = im[B], Cr = re[C], Ci = im[C], Dr = re[D], Di = im[D];
                                const MBr = Br * inv[o] - Bi * inv[o + 1], MBi = Br * inv[o + 1] + Bi * inv[o];
                                const MCr = Cr * inv[o + 2] - Ci * inv[o + 3], MCi = Cr * inv[o + 3] + Ci * inv[o + 2];
                                const MDr = Dr * inv[o + 4] - Di * inv[o + 5], MDi = Dr * inv[o + 5] + Di * inv[o + 4];
                                const T0r = Ar + MCr, T0i = Ai + MCi, T1r = Ar - MCr, T1i = Ai - MCi;
                                const T2r = MBr + MDr, T2i = MBi + MDi, T3r = MDr - MBr, T3i = MDi - MBi;
                                re[A] = T0r + T2r; im[A] = T0i + T2i; re[B] = T1r + T3i; im[B] = T1i - T3r;
                                re[C] = T0r - T2r; im[C] = T0i - T2i; re[D] = T1r - T3i; im[D] = T1i + T3r;
                            }
                        }
                    }
                    for (let i = 0; i < outLen; i++) { const r = re[i] * invN, imv = im[i] * invN; result[i] = Math.sqrt(r * r + imv * imv); }
                    return;
                }
                for (let i = 0; i < size; i++) {
                    const s = samples[i];
                    chRe[i] = s * chirpCos[i];
                    chIm[i] = -s * chirpSin[i];
                }
                for (let idx = 0; idx < bothCount; idx++) {
                    const off = bothOff[idx], outOff = bothOut[idx], off1 = off + quarter;
                    const Ar = chRe[off], Ai = chIm[off], Br = chRe[off1], Bi = chIm[off1];
                    wRe[outOff] = Ar + Br; wIm[outOff] = Ai + Bi;
                    wRe[outOff + 1] = Ar + Bi; wIm[outOff + 1] = Ai - Br;
                    wRe[outOff + 2] = Ar - Br; wIm[outOff + 2] = Ai - Bi;
                    wRe[outOff + 3] = Ar - Bi; wIm[outOff + 3] = Ai + Br;
                }
                for (let idx = 0, sLen = singleOff.length; idx < sLen; idx++) {
                    const off = singleOff[idx], outOff = singleOut[idx];
                    const Ar = chRe[off], Ai = chIm[off];
                    wRe[outOff] = Ar; wIm[outOff] = Ai;
                    wRe[outOff + 1] = Ar; wIm[outOff + 1] = Ai;
                    wRe[outOff + 2] = Ar; wIm[outOff + 2] = Ai;
                    wRe[outOff + 3] = Ar; wIm[outOff + 3] = Ai;
                }
                wasm.bluestein4096(rePtr, imPtr, inRePtr, inImPtr, specRePtr, specImPtr, bitrevPtr, twFwdPtr, twInvPtr, lastInvTwPtr, magOutPtr, outLen);
                result.set(wMagOut.subarray(0, outLen));
            },
        };
    }

    return {
        transformSingle(samples: Float64Array, result: Float32Array) {
            // Pre-multiply by conj(chirp) linearly, then branchless stage 0 of forward FFT.
            for (let i = 0; i < size; i++) {
                const s = samples[i];
                chRe[i] = s * chirpCos[i];
                chIm[i] = -s * chirpSin[i];
            }
            for (let idx = 0; idx < bothCount; idx++) {
                const off = bothOff[idx], outOff = bothOut[idx], off1 = off + quarter;
                const Ar = chRe[off], Ai = chIm[off], Br = chRe[off1], Bi = chIm[off1];
                re[outOff] = Ar + Br; im[outOff] = Ai + Bi;
                re[outOff + 1] = Ar + Bi; im[outOff + 1] = Ai - Br;
                re[outOff + 2] = Ar - Br; im[outOff + 2] = Ai - Bi;
                re[outOff + 3] = Ar - Bi; im[outOff + 3] = Ai + Br;
            }
            for (let idx = 0, sLen = singleOff.length; idx < sLen; idx++) {
                const off = singleOff[idx], outOff = singleOut[idx];
                const Ar = chRe[off], Ai = chIm[off];
                re[outOff] = Ar; im[outOff] = Ai;
                re[outOff + 1] = Ar; im[outOff + 1] = Ai;
                re[outOff + 2] = Ar; im[outOff + 2] = Ai;
                re[outOff + 3] = Ar; im[outOff + 3] = Ai;
            }
            runForwardStages(re, im);

            // Pointwise complex multiply by kernel spectrum
            for (let i = 0; i < n; i++) {
                const rr = re[i], ri = im[i], sr = specRe[i], si = specIm[i];
                inRe[i] = rr * sr - ri * si;
                inIm[i] = rr * si + ri * sr;
            }

            // Stage 0 of inverse FFT (inv = -1)
            for (let t = 0, outOff = 0; t < bitrevLen; t++, outOff += 4) {
                const off = bitrevC[t];
                const Ar = inRe[off], Ai = inIm[off];
                const Br = inRe[off + quarter], Bi = inIm[off + quarter];
                const Cr = inRe[off + half], Ci = inIm[off + half];
                const Dr = inRe[off + threeQuarter], Di = inIm[off + threeQuarter];
                const T0r = Ar + Cr, T0i = Ai + Ci, T1r = Ar - Cr, T1i = Ai - Ci;
                const T2r = Br + Dr, T2i = Bi + Di, T3r = Dr - Br, T3i = Di - Bi;
                re[outOff] = T0r + T2r; im[outOff] = T0i + T2i;
                re[outOff + 1] = T1r + T3i; im[outOff + 1] = T1i - T3r;
                re[outOff + 2] = T0r - T2r; im[outOff + 2] = T0i - T2i;
                re[outOff + 3] = T1r - T3i; im[outOff + 3] = T1i + T3r;
            }

            // Middle stages of inverse FFT (inv = -1)
            for (let s = 0; s < stages.length - 1; s++) {
                const { len, q, inv } = stages[s];
                const q2 = q << 1, q3 = q + q2;
                for (let outOff = 0; outOff < n; outOff += len) {
                    {
                        const B = outOff + q, C = outOff + q2, D = outOff + q3;
                        const Ar = re[outOff], Ai = im[outOff];
                        const Br = re[B], Bi = im[B];
                        const Cr = re[C], Ci = im[C];
                        const Dr = re[D], Di = im[D];
                        const T0r = Ar + Cr, T0i = Ai + Ci, T1r = Ar - Cr, T1i = Ai - Ci;
                        const T2r = Br + Dr, T2i = Bi + Di, T3r = Dr - Br, T3i = Di - Bi;
                        re[outOff] = T0r + T2r; im[outOff] = T0i + T2i;
                        re[B] = T1r + T3i; im[B] = T1i - T3r;
                        re[C] = T0r - T2r; im[C] = T0i - T2i;
                        re[D] = T1r - T3i; im[D] = T1i + T3r;
                    }
                    for (let i = 1, o = 6; i < q; i++, o += 6) {
                        const A = outOff + i, B = A + q, C = A + q2, D = A + q3;
                        const Ar = re[A], Ai = im[A];
                        const Br = re[B], Bi = im[B];
                        const Cr = re[C], Ci = im[C];
                        const Dr = re[D], Di = im[D];

                        const tBr = inv[o], tBi = inv[o + 1];
                        const MBr = Br * tBr - Bi * tBi, MBi = Br * tBi + Bi * tBr;
                        const tCr = inv[o + 2], tCi = inv[o + 3];
                        const MCr = Cr * tCr - Ci * tCi, MCi = Cr * tCi + Ci * tCr;
                        const tDr = inv[o + 4], tDi = inv[o + 5];
                        const MDr = Dr * tDr - Di * tDi, MDi = Dr * tDi + Di * tDr;

                        const T0r = Ar + MCr, T0i = Ai + MCi;
                        const T1r = Ar - MCr, T1i = Ai - MCi;
                        const T2r = MBr + MDr, T2i = MBi + MDi;
                        const T3r = MDr - MBr, T3i = MDi - MBi;

                        re[A] = T0r + T2r; im[A] = T0i + T2i;
                        re[B] = T1r + T3i; im[B] = T1i - T3r;
                        re[C] = T0r - T2r; im[C] = T0i - T2i;
                        re[D] = T1r - T3i; im[D] = T1i + T3r;
                    }
                }
            }

            // Final stage of inverse FFT: only compute outputs 0..result.length - 1!
            const outLen = result.length;
            if (outLen <= quarter) {
                for (let i = 0, o = 0; i < outLen; i++, o += 6) {
                    const B = i + quarter, C = i + half, D = i + threeQuarter;
                    const Ar = re[i], Ai = im[i];
                    const Br = re[B], Bi = im[B];
                    const Cr = re[C], Ci = im[C];
                    const Dr = re[D], Di = im[D];

                    const tBr = lastStageInv[o], tBi = lastStageInv[o + 1];
                    const MBr = Br * tBr - Bi * tBi, MBi = Br * tBi + Bi * tBr;
                    const tCr = lastStageInv[o + 2], tCi = lastStageInv[o + 3];
                    const MCr = Cr * tCr - Ci * tCi, MCi = Cr * tCi + Ci * tCr;
                    const tDr = lastStageInv[o + 4], tDi = lastStageInv[o + 5];
                    const MDr = Dr * tDr - Di * tDi, MDi = Dr * tDi + Di * tDr;

                    const FAr = ((Ar + MCr) + (MBr + MDr)) * invN;
                    const FAi = ((Ai + MCi) + (MBi + MDi)) * invN;
                    result[i] = Math.sqrt(FAr * FAr + FAi * FAi);
                }
            } else {
                for (let i = 0, o = 0; i < quarter; i++, o += 6) {
                    const B = i + quarter, C = i + half, D = i + threeQuarter;
                    const Ar = re[i], Ai = im[i];
                    const Br = re[B], Bi = im[B];
                    const Cr = re[C], Ci = im[C];
                    const Dr = re[D], Di = im[D];

                    const tBr = lastStageInv[o], tBi = lastStageInv[o + 1];
                    const MBr = Br * tBr - Bi * tBi, MBi = Br * tBi + Bi * tBr;
                    const tCr = lastStageInv[o + 2], tCi = lastStageInv[o + 3];
                    const MCr = Cr * tCr - Ci * tCi, MCi = Cr * tCi + Ci * tCr;
                    const tDr = lastStageInv[o + 4], tDi = lastStageInv[o + 5];
                    const MDr = Dr * tDr - Di * tDi, MDi = Dr * tDi + Di * tDr;

                    const T0r = Ar + MCr, T0i = Ai + MCi;
                    const T1r = Ar - MCr, T1i = Ai - MCi;
                    const T2r = MBr + MDr, T2i = MBi + MDi;
                    const T3r = MDr - MBr, T3i = MDi - MBi;

                    const FAr = (T0r + T2r) * invN, FAi = (T0i + T2i) * invN;
                    result[i] = Math.sqrt(FAr * FAr + FAi * FAi);
                    if (B < outLen) {
                        const FBr = (T1r + T3i) * invN, FBi = (T1i - T3r) * invN;
                        result[B] = Math.sqrt(FBr * FBr + FBi * FBi);
                    }
                    if (C < outLen) {
                        const FCr = (T0r - T2r) * invN, FCi = (T0i - T2i) * invN;
                        result[C] = Math.sqrt(FCr * FCr + FCi * FCi);
                    }
                    if (D < outLen) {
                        const FDr = (T1r - T3i) * invN, FDi = (T1i + T3r) * invN;
                        result[D] = Math.sqrt(FDr * FDr + FDi * FDi);
                    }
                }
            }
        },
    };
}

// madmom uses a 1411-sample FFT, so use Bluestein's algorithm.
// Power-of-two transforms use fft.js directly.
export function magnitudeTransform(size: number) {
    const powerOfTwo = (size & (size - 1)) === 0;
    const n = powerOfTwo ? size : 2 ** Math.ceil(Math.log2(2 * size - 1));
    const log2n = Math.round(Math.log2(n));
    if (!powerOfTwo && log2n % 2 === 0 && size > (n >> 2) && size < (n >> 1)) {
        return createBluesteinRadix4Plan(size).transformSingle;
    }
    const fft = new FFT(n);
    const input = new Float64Array(n * 2);
    const output = new Float64Array(n * 2);
    const kernel = new Float64Array(n * 2);
    const spectrum = new Float64Array(n * 2);
    const chirp = new Float64Array(size * 2);
    if (!powerOfTwo) {
        for (let i = 0; i < size; i++) {
            const angle = Math.PI * ((i * i) % (2 * size)) / size;
            chirp[2 * i] = Math.cos(angle);
            chirp[2 * i + 1] = Math.sin(angle);
            kernel[2 * i] = chirp[2 * i];
            kernel[2 * i + 1] = chirp[2 * i + 1];
            if (i) {
                kernel[2 * (n - i)] = chirp[2 * i];
                kernel[2 * (n - i) + 1] = chirp[2 * i + 1];
            }
        }
        fft.transform(spectrum, kernel);
    }
    return (samples: Float64Array, result: Float32Array) => {
        if (powerOfTwo) {
            fft.realTransform(output, samples);
            fft.completeSpectrum(output);
        } else {
            input.fill(0);
            for (let i = 0; i < size; i++) {
                input[2 * i] = samples[i] * chirp[2 * i];
                input[2 * i + 1] = -samples[i] * chirp[2 * i + 1];
            }
            fft.transform(output, input);
            for (let i = 0; i < n; i++) {
                const real = output[2 * i], imag = output[2 * i + 1];
                input[2 * i] = real * spectrum[2 * i] - imag * spectrum[2 * i + 1];
                input[2 * i + 1] = real * spectrum[2 * i + 1] + imag * spectrum[2 * i];
            }
            fft.inverseTransform(output, input);
        }
        for (let i = 0; i < result.length; i++) {
            const real = output[2 * i], imaginary = output[2 * i + 1];
            result[i] = Math.sqrt(real * real + imaginary * imaginary);
        }
    };
}

export const SAMPLE_RATE = 22050;
export const HOP_SIZE = 441;
const frameSize = 1411, halfFrame = 705, fftSize = 1411, bins = 705, bands = 136;
const window = Float32Array.from(preprocessing.window);
const lag = 1;

// Flatten sparse filterbank into contiguous TypedArrays for cache-friendly band accumulation.
const bandOffsets = new Int32Array(bands + 1);
let totalWeights = 0;
for (let b = 0; b < bands; b++) { bandOffsets[b] = totalWeights; totalWeights += preprocessing.filters[b].length; }
bandOffsets[bands] = totalWeights;
const filterBins = new Uint16Array(totalWeights);
const filterWeights = new Float64Array(totalWeights);
for (let b = 0, p = 0; b < bands; b++) {
    for (const [bin, weight] of preprocessing.filters[b]) {
        filterBins[p] = bin;
        filterWeights[p] = weight;
        p++;
    }
}

// Reusable plan and scratch buffers for production 1411-sample STFT.
const plan1411 = createBluesteinRadix4Plan(fftSize);
const samplesA = new Float64Array(fftSize);
const samplesB = new Float64Array(fftSize);
const magA = new Float32Array(bins);
const magB = new Float32Array(bins);

function fillWindowedFrame(pcm: Float32Array, pcmLen: number, startInPcm: number, dst: Float64Array) {
    if (startInPcm >= 0 && startInPcm + frameSize <= pcmLen) {
        for (let i = 0; i < frameSize; i++) dst[i] = pcm[startInPcm + i] * window[i];
    } else {
        const lo = startInPcm < 0 ? -startInPcm : 0;
        const hi = startInPcm + frameSize > pcmLen ? pcmLen - startInPcm : frameSize;
        for (let i = 0; i < lo; i++) dst[i] = 0;
        for (let i = lo; i < hi; i++) dst[i] = pcm[startInPcm + i] * window[i];
        for (let i = hi; i < frameSize; i++) dst[i] = 0;
    }
}

function applyFilterbank(magnitude: Float32Array, base: Float32Array, baseOffset: number) {
    for (let band = 0; band < bands; band++) {
        let value = 0;
        const end = bandOffsets[band + 1];
        for (let p = bandOffsets[band]; p < end; p++) {
            value += magnitude[filterBins[p]] * filterWeights[p];
        }
        base[baseOffset + band] = Math.log10(1 + value);
    }
}

export function extractFeatures(pcm: Float32Array, first = 0, count?: number, totalSamples = pcm.length, pcmOffset = 0) {
    if (!(pcm instanceof Float32Array) || !pcm.length) throw new TypeError('Provide finite mono PCM samples.');
    const pcmLen = pcm.length;
    for (let i = 0; i < pcmLen; i++) {
        const v = pcm[i];
        if (v - v !== 0) throw new TypeError('Provide finite mono PCM samples.');
    }
    const totalFrames = Math.ceil(totalSamples / HOP_SIZE);
    const requested = count ?? totalFrames - first;
    if (!Number.isSafeInteger(first) || !Number.isSafeInteger(requested) || !Number.isSafeInteger(totalSamples) || !Number.isSafeInteger(pcmOffset)
        || first < 0 || requested < 1 || totalSamples < 1 || pcmOffset < 0 || first + requested > totalFrames || pcmOffset + pcmLen > totalSamples) {
        throw new RangeError('Invalid audio window bounds.');
    }
    const requiredBegin = Math.max(0, (first - lag) * HOP_SIZE - halfFrame);
    const requiredEnd = Math.min(totalSamples, (first + requested - 1) * HOP_SIZE + (frameSize - halfFrame));
    if (pcmOffset > requiredBegin || pcmOffset + pcmLen < requiredEnd) throw new RangeError('Audio window is missing FFT or difference context.');
    const end = first + requested;
    const begin = Math.max(0, first - lag);
    const frames = end - begin;
    const base = new Float32Array(frames * bands);
    const baseStart = begin * HOP_SIZE - halfFrame - pcmOffset;
    for (let frame = 0; frame < frames; frame++) {
        fillWindowedFrame(pcm, pcmLen, baseStart + frame * HOP_SIZE, samplesA);
        plan1411.transformSingle(samplesA, magA);
        applyFilterbank(magA, base, frame * bands);
    }
    const output = new Float32Array(requested * bands * 2);
    const startFrame = first - begin;
    for (let f = startFrame; f < frames; f++) {
        const outBase = (f - startFrame) * bands * 2;
        const curBase = f * bands;
        if (f + begin < lag) {
            for (let band = 0; band < bands; band++) {
                output[outBase + band] = base[curBase + band];
            }
        } else {
            const prevBase = (f - lag) * bands;
            for (let band = 0; band < bands; band++) {
                const cur = base[curBase + band];
                output[outBase + band] = cur;
                const diff = cur - base[prevBase + band];
                output[outBase + bands + band] = diff > 0 ? diff : 0;
            }
        }
    }
    return output;
}
