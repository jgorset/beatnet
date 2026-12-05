import states from './dbn.json' with { type: 'json' };
import { getBeatNetWasm } from './wasm.js';
// madmom 0.16.1 DBNDownBeatTrackingProcessor, using exported fixed state spaces.
// Transition/state constants come from Python; all per-recording decoding runs here.
export type Hmm = { states: number[]; pointers: number[]; logTransitions: number[];
    observations: number[]; positions: number[]; initial: number[] };
export type Dbn = { hmms: Hmm[]; threshold: number; observationLambda: number };

type ChainCompiledHmm = {
    kind: 'chain';
    numStates: number;
    numChains: number;
    ringMask: number;
    ringStride: number;
    heads: Int32Array;
    lens: Uint16Array;
    obsType: Uint8Array;
    obsCount: Uint8Array;
    predPtrs: Int32Array;
    predChains: Uint16Array;
    predLogTrans: Float64Array;
    predStartChain: Uint16Array;
    predCount: Uint16Array;
    allContiguous: boolean;
    initial: Float64Array;
    observations: Uint8Array;
    positions: Float64Array;
};

type GeneralCompiledHmm = {
    kind: 'general';
    numStates: number;
    states: Int32Array;
    pointers: Int32Array;
    logTransitions: Float64Array;
    observations: Uint8Array;
    positions: Float64Array;
    initial: Float64Array;
};

type CompiledHmm = ChainCompiledHmm | GeneralCompiledHmm;

const compiledCache = new WeakMap<Hmm, CompiledHmm>();

function compileHmm(hmm: Hmm): CompiledHmm {
    const cached = compiledCache.get(hmm);
    if (cached) return cached;

    const numStates = hmm.initial.length;
    const pointers = Int32Array.from(hmm.pointers);
    const predStates = Int32Array.from(hmm.states);
    const logTransitions = Float64Array.from(hmm.logTransitions);
    const observations = Uint8Array.from(hmm.observations);
    const positions = Float64Array.from(hmm.positions);
    const initial = Float64Array.from(hmm.initial);

    // Detect linear-chain structure (all madmom beat/downbeat HMMs):
    // Each chain starts at a head state, followed by states with single predecessor s-1 and logTransition === 0,
    // observations [obsType repeated k times, then 0...0], and all head predecessors are chain tails.
    const headList: number[] = [];
    for (let s = 0; s < numStates; s++) {
        const p0 = pointers[s], p1 = pointers[s + 1];
        if (p1 - p0 !== 1 || predStates[p0] !== s - 1 || logTransitions[p0] !== 0) headList.push(s);
    }

    const numChains = headList.length;
    let chainValid = numChains > 0 && numChains < numStates && numChains <= 65535;
    const tailToChain = chainValid ? new Int32Array(numStates).fill(-1) : undefined;
    const heads = chainValid ? Int32Array.from(headList) : undefined;
    const lens = chainValid ? new Uint16Array(numChains) : undefined;
    const obsType = chainValid ? new Uint8Array(numChains) : undefined;
    const obsCount = chainValid ? new Uint8Array(numChains) : undefined;
    let maxLen = 0;

    if (chainValid && tailToChain && heads && lens && obsType && obsCount) {
        for (let c = 0; c < numChains; c++) {
            const start = heads[c];
            const stop = c + 1 < numChains ? heads[c + 1] : numStates;
            const len = stop - start;
            if (len < 1) { chainValid = false; break; }
            lens[c] = len;
            if (len > maxLen) maxLen = len;
            tailToChain[stop - 1] = c;
            const firstObs = observations[start];
            if (firstObs !== 1 && firstObs !== 2) { chainValid = false; break; }
            let k = 0;
            while (k < len && observations[start + k] === firstObs) k++;
            for (let j = k; j < len; j++) {
                if (observations[start + j] !== 0) { chainValid = false; break; }
            }
            if (!chainValid) break;
            obsType[c] = firstObs;
            obsCount[c] = k;
        }
    }

    if (chainValid && tailToChain && heads && lens && obsType && obsCount) {
        let totalPreds = 0;
        for (let c = 0; c < numChains; c++) {
            const h = heads[c];
            const p0 = pointers[h], p1 = pointers[h + 1];
            totalPreds += p1 - p0;
            for (let p = p0; p < p1; p++) {
                if (tailToChain[predStates[p]] < 0) { chainValid = false; break; }
            }
            if (!chainValid) break;
        }
        if (chainValid) {
            const predPtrs = new Int32Array(numChains + 1);
            const predChains = new Uint16Array(totalPreds);
            const predLogTrans = new Float64Array(totalPreds);
            const predStartChain = new Uint16Array(numChains);
            const predCount = new Uint16Array(numChains);
            let allContiguous = true;
            let outP = 0;
            for (let c = 0; c < numChains; c++) {
                predPtrs[c] = outP;
                const h = heads[c];
                const pStart = pointers[h], pEnd = pointers[h + 1];
                const deg = pEnd - pStart;
                predCount[c] = deg;
                const firstPred = deg > 0 ? tailToChain[predStates[pStart]] : 0;
                predStartChain[c] = firstPred;
                for (let p = pStart, idx = 0; p < pEnd; p++, idx++) {
                    const pc = tailToChain[predStates[p]];
                    if (pc !== firstPred + idx) allContiguous = false;
                    predChains[outP] = pc;
                    predLogTrans[outP] = logTransitions[p];
                    outP++;
                }
            }
            predPtrs[numChains] = outP;
            let ringStride = 1;
            while (ringStride <= maxLen) ringStride <<= 1;
            const compiled: ChainCompiledHmm = {
                kind: 'chain', numStates, numChains, ringStride, ringMask: ringStride - 1,
                heads, lens, obsType, obsCount, predPtrs, predChains, predLogTrans,
                predStartChain, predCount, allContiguous,
                initial, observations, positions,
            };
            compiledCache.set(hmm, compiled);
            return compiled;
        }
    }

    const compiled: GeneralCompiledHmm = {
        kind: 'general', numStates, states: predStates, pointers, logTransitions, observations, positions, initial,
    };
    compiledCache.set(hmm, compiled);
    return compiled;
}

export function decodeDbn(scores: Float32Array, config: Dbn = states) {
    if (!(scores instanceof Float32Array) || scores.length % 2) throw new TypeError('Provide finite interleaved beat and downbeat probabilities.');
    const len = scores.length;
    for (let i = 0; i < len; i++) {
        const v = scores[i];
        if (v - v !== 0) throw new TypeError('Provide finite interleaved beat and downbeat probabilities.');
    }
    const threshold = config.threshold;
    let first = -1, last = 0;
    for (let i = 0; i < len; i += 2) {
        const b = scores[i], d = scores[i + 1];
        if (b < 0 || d < 0 || b + d > 1.000001) throw new RangeError('Invalid beat probabilities.');
        if (b >= threshold || d >= threshold) {
            const frame = i >>> 1;
            if (first < 0) first = frame;
            last = frame + 1;
        }
    }
    if (first < 0) return { beats: [], downbeats: [], workingBytes: 0 };

    const frames = last - first;
    const invLambda = 1 / (config.observationLambda - 1);
    const densities = new Float64Array(frames * 3);
    let allD0Finite = true;
    let sumD0 = 0;
    for (let t = 0; t < frames; t++) {
        const idx = (first + t) << 1;
        const beat = scores[idx], downbeat = scores[idx + 1];
        const d0 = Math.log((1 - beat - downbeat) * invLambda);
        densities[3 * t] = d0;
        densities[3 * t + 1] = Math.log(beat);
        densities[3 * t + 2] = Math.log(downbeat);
        if (!Number.isFinite(d0)) allD0Finite = false;
        else sumD0 += d0;
    }

    const compiledHmms = config.hmms.map(compileHmm);
    const useChain = allD0Finite && compiledHmms.every(h => h.kind === 'chain');

    if (useChain) {
        return decodeChainDbn(scores, first, frames, densities, sumD0, compiledHmms as ChainCompiledHmm[]);
    }
    return decodeGeneralDbn(scores, first, frames, densities, compiledHmms);
}

function decodeChainDbn(
    scores: Float32Array,
    first: number,
    frames: number,
    densities: Float64Array,
    sumD0: number,
    hmms: ChainCompiledHmm[],
) {
    // Normalized log-emission deltas: delta1[t] = d1[t] - d0[t], delta2[t] = d2[t] - d0[t].
    // Padded with 0s past `frames` so partial head runs at the end of the recording truncate cleanly.
    let maxObsCount = 1;
    for (const h of hmms) for (let c = 0; c < h.numChains; c++) if (h.obsCount[c] > maxObsCount) maxObsCount = h.obsCount[c];
    const pad = maxObsCount;
    const delta1 = new Float64Array(frames + pad);
    const delta2 = new Float64Array(frames + pad);
    for (let t = 0; t < frames; t++) {
        const d0 = densities[3 * t];
        delta1[t] = densities[3 * t + 1] - d0;
        delta2[t] = densities[3 * t + 2] - d0;
    }

    // Precompute head-run sums for k = 1..maxObsCount (typically 1..4) so each chain step is O(1).
    const bonus1: Float64Array[] = new Array(maxObsCount + 1);
    const bonus2: Float64Array[] = new Array(maxObsCount + 1);
    bonus1[1] = delta1;
    bonus2[1] = delta2;
    for (let k = 2; k <= maxObsCount; k++) {
        const b1 = new Float64Array(frames), b2 = new Float64Array(frames);
        const prev1 = bonus1[k - 1], prev2 = bonus2[k - 1];
        for (let t = 0; t < frames; t++) {
            b1[t] = prev1[t] + delta1[t + k - 1];
            b2[t] = prev2[t] + delta2[t + k - 1];
        }
        bonus1[k] = b1;
        bonus2[k] = b2;
    }

    const block = 500;
    let workingBytes = densities.byteLength + (delta1.byteLength + delta2.byteLength) * maxObsCount;
    let winner: {
        hmm: ChainCompiledHmm;
        score: number;
        chain: number;
        offset: number;
        checkpoints: Float64Array[];
    } | undefined;

    const initRing = (hmm: ChainCompiledHmm, ring: Float64Array) => {
        const { numChains, ringMask, heads, lens, obsType, obsCount, initial } = hmm;
        ring.fill(-Infinity);
        for (let c = 0; c < numChains; c++) {
            const h = heads[c], L = lens[c], k = obsCount[c];
            const delta = obsType[c] === 1 ? delta1 : delta2;
            for (let j = L - 1; j >= 0; j--) {
                const m = L - 2 - j;
                if (m >= frames) break;
                let sum = initial[h + j];
                const lastObsU = Math.min(m, k - 2 - j);
                for (let u = 0; u <= lastObsU; u++) sum += delta[u];
                const slot = (m - (L - 1)) & ringMask;
                ring[slot * numChains + c] = sum;
            }
        }
    };

    const frameBonus = new Float64Array(maxObsCount * 2);
    const wasm = getBeatNetWasm();
    // DBN arena starts at byte offset 600 KB in the 2 MB WASM memory (FFT uses 0..~420 KB).
    const DBN_ARENA = 614400;

    const runBlockWasm = (
        hmm: ChainCompiledHmm,
        ring: Float64Array,
        chainBonusIdx: Uint8Array,
        trace: Uint16Array | null,
    ) => {
        if (!wasm || !hmm.allContiguous) return null;
        const { numChains, ringStride, ringMask, lens, predPtrs, predStartChain, predCount, predLogTrans } = hmm;
        const bonusStride = maxObsCount * 2;
        const align8 = (x: number) => (x + 7) & ~7;
        let ptr = DBN_ARENA;
        const alloc = (bytes: number) => { const p = align8(ptr); ptr = p + bytes; return p; };
        const predPtrsP = alloc(predPtrs.byteLength);
        const predStartP = alloc(predStartChain.byteLength);
        const predCountP = alloc(predCount.byteLength);
        const predLogTransP = alloc(predLogTrans.byteLength);
        const lensP = alloc(lens.byteLength);
        const chainBonusIdxP = alloc(chainBonusIdx.byteLength);
        const frameBonusesP = alloc(block * bonusStride * 8);
        const ringP = alloc(ring.byteLength);
        const tailScoresP = alloc(numChains * 8);
        const traceP = trace ? alloc(block * numChains * 2) : -1;
        if (ptr > wasm.mem.buffer.byteLength) return null;

        const buf = wasm.mem.buffer;
        new Int32Array(buf, predPtrsP, predPtrs.length).set(predPtrs);
        new Uint16Array(buf, predStartP, predStartChain.length).set(predStartChain);
        new Uint16Array(buf, predCountP, predCount.length).set(predCount);
        new Float64Array(buf, predLogTransP, predLogTrans.length).set(predLogTrans);
        new Uint16Array(buf, lensP, lens.length).set(lens);
        new Uint8Array(buf, chainBonusIdxP, chainBonusIdx.length).set(chainBonusIdx);
        const wFrameBonuses = new Float64Array(buf, frameBonusesP, block * bonusStride);
        const wRing = new Float64Array(buf, ringP, ring.length);
        const wTrace = trace ? new Uint16Array(buf, traceP, block * numChains) : null;

        return {
            wRing,
            wTrace,
            run(tStart: number, tStop: number) {
                const count = tStop - tStart;
                for (let i = 0; i < count; i++) {
                    const t = tStart + i;
                    const base = i * bonusStride;
                    for (let k = 1; k <= maxObsCount; k++) {
                        wFrameBonuses[base + k - 1] = bonus1[k][t];
                        wFrameBonuses[base + maxObsCount + k - 1] = bonus2[k][t];
                    }
                }
                wasm.dbnRunBlock(
                    tStart, tStop, numChains, ringMask,
                    predPtrsP, predStartP, predCountP, predLogTransP,
                    lensP, chainBonusIdxP, frameBonusesP, bonusStride,
                    ringP, tailScoresP, traceP,
                );
            },
        };
    };

    for (const hmm of hmms) {
        const { numChains, ringStride, ringMask, heads, lens, obsType, obsCount, predPtrs, predChains, predLogTrans, predStartChain, predCount, allContiguous, initial } = hmm;
        // Time-major layout: ring[slot * numChains + c] keeps per-frame writes contiguous in L1 cache.
        const ring = new Float64Array(ringStride * numChains);
        const tailScores = new Float64Array(numChains);
        const chainBonusIdx = new Uint8Array(numChains);
        for (let c = 0; c < numChains; c++) {
            chainBonusIdx[c] = (obsType[c] === 1 ? 0 : maxObsCount) + (obsCount[c] - 1);
        }
        initRing(hmm, ring);
        const checkpoints: Float64Array[] = [];

        const wasmRunner = runBlockWasm(hmm, ring, chainBonusIdx, null);
        if (wasmRunner) {
            wasmRunner.wRing.set(ring);
            for (let start = 0; start < frames; start += block) {
                checkpoints.push(wasmRunner.wRing.slice());
                wasmRunner.run(start, Math.min(frames, start + block));
            }
            ring.set(wasmRunner.wRing);
        } else {
            for (let t = 0; t < frames; t++) {
                if (t % block === 0) checkpoints.push(ring.slice());
                const writeBase = (t & ringMask) * numChains;
                for (let k = 1; k <= maxObsCount; k++) {
                    frameBonus[k - 1] = bonus1[k][t];
                    frameBonus[maxObsCount + k - 1] = bonus2[k][t];
                }
                for (let c = 0; c < numChains; c++) {
                    tailScores[c] = ring[((t - lens[c]) & ringMask) * numChains + c];
                }
                if (allContiguous) {
                    for (let c = 0; c < numChains; c++) {
                        let best = -Infinity;
                        let p = predPtrs[c];
                        let pc = predStartChain[c];
                        const pEnd = p + predCount[c];
                        const pEnd4 = pEnd - 3;
                        for (; p < pEnd4; p += 4, pc += 4) {
                            const c0 = tailScores[pc] + predLogTrans[p];
                            if (c0 > best) best = c0;
                            const c1 = tailScores[pc + 1] + predLogTrans[p + 1];
                            if (c1 > best) best = c1;
                            const c2 = tailScores[pc + 2] + predLogTrans[p + 2];
                            if (c2 > best) best = c2;
                            const c3 = tailScores[pc + 3] + predLogTrans[p + 3];
                            if (c3 > best) best = c3;
                        }
                        for (; p < pEnd; p++, pc++) {
                            const cand = tailScores[pc] + predLogTrans[p];
                            if (cand > best) best = cand;
                        }
                        ring[writeBase + c] = best + frameBonus[chainBonusIdx[c]];
                    }
                } else {
                    for (let c = 0; c < numChains; c++) {
                        let best = -Infinity;
                        for (let p = predPtrs[c], pEnd = predPtrs[c + 1]; p < pEnd; p++) {
                            const cand = tailScores[predChains[p]] + predLogTrans[p];
                            if (cand > best) best = cand;
                        }
                        ring[writeBase + c] = best + frameBonus[chainBonusIdx[c]];
                    }
                }
            }
        }

        // Find the best final state (c, j) across all states at frame t = frames - 1.
        let bestScore = -Infinity, bestChain = 0, bestOffset = 0;
        for (let c = 0; c < numChains; c++) {
            const h = heads[c], L = lens[c], k = obsCount[c];
            const delta = obsType[c] === 1 ? delta1 : delta2;
            for (let j = 0; j < L; j++) {
                const t0 = frames - 1 - j;
                let score: number;
                if (t0 >= 0) {
                    score = ring[(t0 & ringMask) * numChains + c];
                } else {
                    const jStart = j - frames;
                    score = initial[h + jStart];
                    const lastObsU = Math.min(frames - 1, k - 2 - jStart);
                    for (let u = 0; u <= lastObsU; u++) score += delta[u];
                }
                if (score > bestScore) {
                    bestScore = score;
                    bestChain = c;
                    bestOffset = j;
                }
            }
        }

        const totalScore = bestScore + sumD0;
        if (!winner || totalScore > winner.score) {
            winner = { hmm, score: totalScore, chain: bestChain, offset: bestOffset, checkpoints };
        }
        workingBytes = Math.max(workingBytes, densities.byteLength + ring.byteLength * (checkpoints.length + 1) + tailScores.byteLength);
    }

    if (!winner || !Number.isFinite(winner.score)) return { beats: [], downbeats: [], workingBytes };

    // Checkpointed traceback on the winning HMM (only stores predecessor chains for the C chain heads).
    const { hmm, checkpoints } = winner;
    const { numChains, ringMask, heads, lens, obsType, obsCount, predPtrs, predChains, predLogTrans, predStartChain, predCount, allContiguous } = hmm;
    const chainBonusIdx = new Uint8Array(numChains);
    for (let c = 0; c < numChains; c++) {
        chainBonusIdx[c] = (obsType[c] === 1 ? 0 : maxObsCount) + (obsCount[c] - 1);
    }
    const path = new Uint32Array(frames);
    const trace = new Uint16Array(block * numChains);
    const tailScores = new Float64Array(numChains);
    workingBytes += trace.byteLength + path.byteLength;

    let curChain = winner.chain;
    let curOffset = winner.offset;
    let tCursor = frames - 1;

    const tbWasm = runBlockWasm(hmm, checkpoints[0], chainBonusIdx, trace);

    for (let chunk = checkpoints.length - 1; chunk >= 0 && tCursor >= 0; chunk--) {
        const start = chunk * block;
        const stop = Math.min(frames, start + block);
        if (tCursor < start) continue;
        let activeTrace = trace;
        if (tbWasm && tbWasm.wTrace) {
            tbWasm.wRing.set(checkpoints[chunk]);
            tbWasm.run(start, stop);
            activeTrace = tbWasm.wTrace;
        } else {
            const ring = checkpoints[chunk].slice();
            for (let t = start; t < stop; t++) {
                const writeBase = (t & ringMask) * numChains;
                const traceBase = (t - start) * numChains;
                for (let k = 1; k <= maxObsCount; k++) {
                    frameBonus[k - 1] = bonus1[k][t];
                    frameBonus[maxObsCount + k - 1] = bonus2[k][t];
                }
                for (let c = 0; c < numChains; c++) {
                    tailScores[c] = ring[((t - lens[c]) & ringMask) * numChains + c];
                }
                if (allContiguous) {
                    for (let c = 0; c < numChains; c++) {
                        let best = -Infinity, pred = 0;
                        let p = predPtrs[c], pc = predStartChain[c];
                        const pEnd = p + predCount[c];
                        for (; p < pEnd; p++, pc++) {
                            const cand = tailScores[pc] + predLogTrans[p];
                            if (cand > best) { best = cand; pred = pc; }
                        }
                        ring[writeBase + c] = best + frameBonus[chainBonusIdx[c]];
                        trace[traceBase + c] = pred;
                    }
                } else {
                    for (let c = 0; c < numChains; c++) {
                        let best = -Infinity, pred = 0;
                        for (let p = predPtrs[c], pEnd = predPtrs[c + 1]; p < pEnd; p++) {
                            const pc = predChains[p];
                            const cand = tailScores[pc] + predLogTrans[p];
                            if (cand > best) { best = cand; pred = pc; }
                        }
                        ring[writeBase + c] = best + frameBonus[chainBonusIdx[c]];
                        trace[traceBase + c] = pred;
                    }
                }
            }
        }
        while (tCursor >= start) {
            const h = heads[curChain];
            const steps = Math.min(curOffset, tCursor - start);
            for (let s = 0; s <= steps; s++) {
                path[tCursor - s] = h + curOffset - s;
            }
            tCursor -= steps;
            curOffset -= steps;
            if (curOffset === 0) {
                const pred = activeTrace[(tCursor - start) * numChains + curChain];
                tCursor--;
                curChain = pred;
                curOffset = lens[curChain] - 1;
            } else {
                tCursor--;
                curOffset--;
            }
        }
    }

    return extractEvents(scores, first, frames, path, hmm.observations, hmm.positions, workingBytes);
}

function decodeGeneralDbn(
    scores: Float32Array,
    first: number,
    frames: number,
    densities: Float64Array,
    compiledHmms: CompiledHmm[],
) {
    const block = 500;
    let workingBytes = densities.byteLength;
    let winner: { hmm: GeneralCompiledHmm; score: number; state: number; checkpoints: Float64Array[] } | undefined;

    const toGeneral = (h: CompiledHmm): GeneralCompiledHmm => {
        if (h.kind === 'general') return h;
        // Reconstruct general arrays from chain HMM if d0 hit -Infinity
        const numStates = h.numStates;
        const pointers = new Int32Array(numStates + 1);
        let edges = 0;
        for (let c = 0; c < h.numChains; c++) {
            edges += (h.predPtrs[c + 1] - h.predPtrs[c]) + (h.lens[c] - 1);
        }
        const st = new Int32Array(edges);
        const lt = new Float64Array(edges);
        let p = 0;
        for (let c = 0; c < h.numChains; c++) {
            const head = h.heads[c];
            pointers[head] = p;
            for (let k = h.predPtrs[c]; k < h.predPtrs[c + 1]; k++) {
                const pc = h.predChains[k];
                st[p] = h.heads[pc] + h.lens[pc] - 1;
                lt[p] = h.predLogTrans[k];
                p++;
            }
            for (let j = 1; j < h.lens[c]; j++) {
                pointers[head + j] = p;
                st[p] = head + j - 1;
                lt[p] = 0;
                p++;
            }
        }
        pointers[numStates] = p;
        return { kind: 'general', numStates, states: st, pointers, logTransitions: lt, observations: h.observations, positions: h.positions, initial: h.initial };
    };

    const advance = (hmm: GeneralCompiledHmm, previous: Float64Array, next: Float64Array, t: number, trace?: Uint32Array, offset = 0) => {
        const { states: st, pointers, logTransitions, observations } = hmm;
        const dBase = t * 3;
        const d0 = densities[dBase], d1 = densities[dBase + 1], d2 = densities[dBase + 2];
        const n = next.length;
        for (let state = 0; state < n; state++) {
            let best = -Infinity, predecessor = 0;
            for (let p = pointers[state], pEnd = pointers[state + 1]; p < pEnd; p++) {
                const ps = st[p];
                const candidate = previous[ps] + logTransitions[p];
                if (candidate > best) { best = candidate; predecessor = ps; }
            }
            const obs = observations[state];
            next[state] = best + (obs === 0 ? d0 : obs === 1 ? d1 : d2);
            if (trace) trace[offset + state] = predecessor;
        }
    };

    for (const raw of compiledHmms) {
        const hmm = toGeneral(raw);
        let previous = hmm.initial.slice(), next = new Float64Array(hmm.numStates);
        const checkpoints: Float64Array[] = [];
        for (let t = 0; t < frames; t++) {
            if (t % block === 0) checkpoints.push(previous.slice());
            advance(hmm, previous, next, t);
            [previous, next] = [next, previous];
        }
        let state = 0;
        for (let s = 1; s < previous.length; s++) if (previous[s] > previous[state]) state = s;
        if (!winner || previous[state] > winner.score) winner = { hmm, score: previous[state], state, checkpoints };
        workingBytes = Math.max(workingBytes, densities.byteLength + previous.byteLength * (checkpoints.length + 2));
    }

    if (!winner || !Number.isFinite(winner.score)) return { beats: [], downbeats: [], workingBytes };
    const { hmm, checkpoints } = winner;
    const path = new Uint32Array(frames);
    const numStates = hmm.numStates;
    const trace = new Uint32Array(block * numStates);
    workingBytes += trace.byteLength + path.byteLength;
    let state = winner.state;
    for (let chunk = checkpoints.length - 1; chunk >= 0; chunk--) {
        const start = chunk * block, stop = Math.min(frames, start + block);
        let previous = checkpoints[chunk].slice(), next = new Float64Array(numStates);
        for (let t = start; t < stop; t++) {
            advance(hmm, previous, next, t, trace, (t - start) * numStates);
            [previous, next] = [next, previous];
        }
        for (let t = stop - 1; t >= start; t--) {
            path[t] = state;
            state = trace[(t - start) * numStates + state];
        }
    }
    return extractEvents(scores, first, frames, path, hmm.observations, hmm.positions, workingBytes);
}

function extractEvents(
    scores: Float32Array,
    first: number,
    frames: number,
    path: Uint32Array,
    observations: Uint8Array,
    positions: Float64Array,
    workingBytes: number,
) {
    const beats: number[] = [], downbeats: number[] = [];
    for (let t = 0; t < frames;) {
        if (observations[path[t]] < 1) { t++; continue; }
        const start = t;
        while (t < frames && observations[path[t]] >= 1) t++;
        let peak = start, value = -Infinity;
        for (let p = start; p < t; p++) {
            const idx = (first + p) << 1;
            const b = scores[idx], d = scores[idx + 1];
            const candidate = b > d ? b : d;
            if (candidate > value) { value = candidate; peak = p; }
        }
        const time = (first + peak) / 50;
        beats.push(time);
        if (Math.floor(positions[path[peak]]) === 0) downbeats.push(time);
    }
    return { beats, downbeats, workingBytes };
}
