// 使用本地 Qwen 可视化 ONNX 模型重新生成 src/constants/examples/qwen0.js。
// 需要 onnxruntime-node：npm install --no-save onnxruntime-node@1.23.0
import ort from 'onnxruntime-node';
import { env, AutoTokenizer } from '@xenova/transformers';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.join(__dirname, '..');
const MODEL_ID = 'qwen2.5-0.5b-instruct';
const VIS_PATH =
	process.env.VIS_MODEL ||
	path.join(PROJECT_ROOT, 'static', 'model-qwen', 'qwen2.5-0.5b-instruct-vis-int8.onnx');
const OUT_PATH =
	process.env.OUT_JS || path.join(PROJECT_ROOT, 'src', 'constants', 'examples', 'qwen0.js');

const NUM_LAYERS = 24;
const KV_HEADS = 2;
const HEAD_DIM = 64;
const PROMPT = '今天天气很好，我们一起去';
const round = (v) => Math.round(v * 1e4) / 1e4;

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = path.join(PROJECT_ROOT, 'static', 'model-qwen');

const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const session = await ort.InferenceSession.create(VIS_PATH);
const ids = Array.from(tokenizer.encode(PROMPT), Number);
const L = ids.length;

const i64 = (arr, dims) => new ort.Tensor('int64', BigInt64Array.from(arr.map(BigInt)), dims);
const feeds = {
	input_ids: i64(ids, [1, L]),
	attention_mask: i64(Array(L).fill(1), [1, L]),
	position_ids: i64(Array.from({ length: L }, (_, i) => i), [1, L])
};
for (let i = 0; i < NUM_LAYERS; i++) {
	feeds[`past_key_values.${i}.key`] = new ort.Tensor('float32', new Float32Array(0), [
		1,
		KV_HEADS,
		0,
		HEAD_DIM
	]);
	feeds[`past_key_values.${i}.value`] = new ort.Tensor('float32', new Float32Array(0), [
		1,
		KV_HEADS,
		0,
		HEAD_DIM
	]);
}
const out = await session.run(feeds);

const logitsF32 = out['linear_output'].data;
const logits = Array.from(logitsF32, round);

const outputs = {};
for (let i = 0; i < NUM_LAYERS; i++) {
	const raw = out[`layer_${i}_attn`].data;
	const masked = out[`layer_${i}_attn_masked`].data;
	const soft = out[`layer_${i}_attn_softmax`].data;
	for (let j = 0; j < 14; j++) {
		const base = j * L * L;
		const raw2d = [];
		const masked2d = [];
		const soft2d = [];
		for (let r = 0; r < L; r++) {
			const rawRow = [];
			const maskRow = [];
			const softRow = [];
			for (let c = 0; c < L; c++) {
				const idx = base + r * L + c;
				rawRow.push(round(raw[idx]));
				if (c <= r) {
					maskRow.push(round(masked[idx]));
					softRow.push(round(soft[idx]));
				} else {
					maskRow.push(null);
					softRow.push(null);
				}
			}
			raw2d.push(rawRow);
			masked2d.push(maskRow);
			soft2d.push(softRow);
		}
		outputs[`block_${i}_attn_head_${j}_attn`] = { data: raw2d };
		outputs[`block_${i}_attn_head_${j}_attn_masked`] = { data: masked2d };
		outputs[`block_${i}_attn_head_${j}_attn_dropout`] = { data: soft2d };
	}
}

// 与前端 top-k(5) + temperature 0.8 的采样计算保持一致
const K = 5;
const TEMPERATURE = 0.8;
const sorted = Array.from(logitsF32)
	.map((logit, index) => ({ tokenId: index, logit }))
	.sort((a, b) => b.logit - a.logit)
	.slice(0, 50);
const scaled = sorted.map((item) => ({ ...item, scaledLogit: item.logit / TEMPERATURE }));
const filtered = scaled.map((item, index) => ({
	...item,
	topKLogit: index < K ? item.scaledLogit : -Infinity
}));
const maxLogit = Math.max(...filtered.slice(0, K).map((item) => item.topKLogit));
const exps = filtered.map((item) =>
	item.topKLogit === -Infinity ? 0 : Math.exp(item.topKLogit - maxLogit)
);
const sumExps = exps.reduce((a, b) => a + b, 0);
const formatToken = (t) =>
	t
		.replace(/\n/g, '[NEWLINE]')
		.replace(/\t/g, '[TAB]')
		.replace(/\r/g, '[CR]')
		.replace(/\s{2,}/g, (m) => `[${m.length} SPACES]`);
const probabilities = filtered.map((item, i) => ({
	...item,
	rank: i,
	token: formatToken(tokenizer.decode([item.tokenId])),
	expLogit: exps[i],
	probability: exps[i] / sumExps
}));
const tokens = ids.map((id) => tokenizer.decode([id]));

const data = {
	prompt: PROMPT,
	tokens,
	tokenIds: ids,
	logits,
	outputs,
	probabilities,
	sampled: probabilities[0]
};

const js = `// 由 scripts/make_cached_example.mjs 生成，用于模型加载期间的初始展示\nexport const qwen0 = ${JSON.stringify(data)};\n`;
fs.writeFileSync(OUT_PATH, js);
console.log('wrote', OUT_PATH, (js.length / 1048576).toFixed(2), 'MB');
console.log('tokens:', JSON.stringify(tokens));
console.log(
	'top5:',
	probabilities
		.slice(0, 5)
		.map((p) => `${p.token} ${(p.probability * 100).toFixed(1)}%`)
);
