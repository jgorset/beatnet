import * as ort from 'onnxruntime-web/webgpu';

export type Progress = (stage: string, completed?: number, total?: number) => void;
export type FeatureWindow = (first: number, count: number) => Promise<Float32Array>;

function allFinite(values: Float32Array) {
    for (let i = 0, n = values.length; i < n; i++) {
        const v = values[i];
        if (v - v !== 0) return false;
    }
    return true;
}

/** Carry recurrent state across 500-frame windows and reset it for each recording. */
export async function inferBeatNet(session: Pick<ort.InferenceSession, 'run'>, frames: number,
    input: FeatureWindow, onProgress?: Progress, signal?: AbortSignal) {
    if (!Number.isSafeInteger(frames) || frames < 1) throw new RangeError('Provide a positive frame count.');
    signal?.throwIfAborted();
    let hidden: ort.Tensor = new ort.Tensor('float32', new Float32Array(300), [2, 1, 150]);
    let cell: ort.Tensor = new ort.Tensor('float32', new Float32Array(300), [2, 1, 150]);
    const scores = new Float32Array(frames * 2);
    try {
        for (let first = 0; first < frames; first += 500) {
            const count = Math.min(500, frames - first);
            signal?.throwIfAborted();
            onProgress?.('BeatNet inference', first, frames);
            const values = await input(first, count);
            signal?.throwIfAborted();
            if (!(values instanceof Float32Array) || values.length !== count * 272 || !allFinite(values)) {
                throw new TypeError('Invalid BeatNet feature window.');
            }
            const features = new ort.Tensor('float32', values, [1, count, 272]);
            let result: ort.InferenceSession.OnnxValueMapType | undefined;
            try {
                result = await session.run({ features, hidden, cell });
                signal?.throwIfAborted();
                const probabilities = result.probabilities;
                const pDims = probabilities?.dims;
                if (!probabilities || !(probabilities.data instanceof Float32Array) ||
                    pDims.length !== 3 || pDims[0] !== 1 || pDims[1] !== count || pDims[2] !== 3 ||
                    !allFinite(probabilities.data)) {
                    throw new TypeError('Invalid BeatNet probability output.');
                }
                for (const state of [result.hiddenOut, result.cellOut]) {
                    const sDims = state?.dims;
                    if (!state || !(state.data instanceof Float32Array) ||
                        sDims.length !== 3 || sDims[0] !== 2 || sDims[1] !== 1 || sDims[2] !== 150 ||
                        !allFinite(state.data)) throw new TypeError('Invalid BeatNet recurrent state.');
                }
                const probData = probabilities.data;
                for (let i = 0; i < count; i++) {
                    const pIdx = i * 3;
                    const beat = probData[pIdx], downbeat = probData[pIdx + 1], other = probData[pIdx + 2];
                    if (beat < 0 || downbeat < 0 || other < 0 || Math.abs(beat + downbeat + other - 1) > .000001) {
                        throw new RangeError('Invalid BeatNet probabilities.');
                    }
                    const sIdx = (first + i) << 1;
                    scores[sIdx] = beat;
                    scores[sIdx + 1] = downbeat;
                }
                hidden.dispose(); cell.dispose();
                hidden = result.hiddenOut; cell = result.cellOut;
            } finally {
                features.dispose();
                for (const tensor of new Set(Object.values(result ?? {}))) {
                    if (tensor !== hidden && tensor !== cell) tensor.dispose();
                }
            }
        }
    } finally { hidden.dispose(); cell.dispose(); }
    return scores;
}
