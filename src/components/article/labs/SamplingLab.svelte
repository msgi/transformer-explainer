<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import Katex from '~/utils/Katex.svelte';

	const CANDS = [
		{ word: '公园', logit: 3.0 },
		{ word: '爬山', logit: 2.8 },
		{ word: '看看', logit: 1.5 },
		{ word: '散步', logit: 1.1 },
		{ word: '商场', logit: 0.6 },
		{ word: '火星', logit: -1.6 }
	];

	const STAGES = [
		{
			label: '采样流程',
			formula:
				'p_i = \\frac{\\exp(z_i / T)}{\\sum_{j=1}^{V} \\exp(z_j / T)}, \\qquad \\text{过滤后重新归一化再采样}'
		},
		{
			label: '温度的作用',
			formula: 'T \\downarrow \\;\\Rightarrow\\; \\text{分布更尖锐}, \\qquad T \\uparrow \\;\\Rightarrow\\; \\text{分布更平坦}'
		},
		{
			label: '贪心与 Beam Search',
			formula:
				'\\text{greedy: } y_t = \\arg\\max_i p_i, \\qquad \\text{beam: } \\arg\\max_{y_{1:t}} \\prod_{\\tau=1}^{t} p(y_\\tau \\mid y_{<\\tau})'
		}
	];

	const PRESETS = [
		{ label: '稳定', t: 0.3, k: 3, p: 0.9 },
		{ label: '平衡', t: 0.8, k: 5, p: 0.9 },
		{ label: '发散', t: 1.5, k: 6, p: 1.0 },
		{ label: '贪心', t: 1.0, k: 1, p: 1.0 }
	];

	const TEMP_COMPARE = [0.3, 1.0, 1.5];

	const BEAM_L1 = [
		{ text: '公园', p: 0.42, keep: true },
		{ text: '爬山', p: 0.33, keep: true },
		{ text: '看看', p: 0.15, keep: false },
		{ text: '其他', p: 0.1, keep: false }
	];
	const BEAM_L2 = [
		{ path: '公园 → 散步', p: 0.21, keep: true },
		{ path: '爬山 → 吧', p: 0.1485, keep: true },
		{ path: '公园 → 野餐', p: 0.126, keep: false },
		{ path: '爬山 → 锻炼', p: 0.1155, keep: false },
		{ path: '公园 → 玩', p: 0.084, keep: false },
		{ path: '爬山 → 看日出', p: 0.066, keep: false }
	];

	let stage = 0;
	let frame = 0;
	let temperature = 1;
	let topK = 6;
	let topP = 1;
	let timer: ReturnType<typeof setInterval> | undefined;

	onMount(() => {
		timer = setInterval(() => {
			frame += 1;
		}, 1500);
	});

	onDestroy(() => {
		if (timer) clearInterval(timer);
	});

	let prevStage = -1;
	let tempProb: number[] = [];
	let order: { p: number; i: number }[] = [];
	let kKept: number[] = [];
	let afterK: number[] = [];
	let afterKSum = 0;
	let pKept: number[] = [];
	let finalProbs: number[] = [];
	let u = 0;
	let sampledIndex = 0;
	let sampledRange = { start: 0, end: 0 };
	let segments: { word: string; prob: number; start: number; end: number }[] = [];
	let beamStep = 0;

	$: if (stage !== prevStage) {
		prevStage = stage;
		frame = 0;
	}

	const softmaxAt = (logits: number[], T: number) => {
		const exps = logits.map((z) => Math.exp(z / T));
		const sum = exps.reduce((a, b) => a + b, 0);
		return exps.map((e) => e / sum);
	};

	$: tempProb = softmaxAt(
		CANDS.map((c) => c.logit),
		temperature
	);
	$: order = tempProb.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
	$: kKept = order.slice(0, Math.max(1, Math.min(topK, CANDS.length))).map((o) => o.i);
	$: afterK = tempProb.map((p, i) => (kKept.includes(i) ? p : 0));
	$: afterKSum = afterK.reduce((a, b) => a + b, 0);
	$: pKept = (() => {
		const sorted = kKept.slice().sort((a, b) => afterK[b] - afterK[a]);
		const total = afterKSum || 1;
		let cum = 0;
		const keep: number[] = [];
		for (const i of sorted) {
			keep.push(i);
			cum += afterK[i] / total;
			if (cum >= topP - 1e-12) break;
		}
		return keep;
	})();
	$: finalProbs = (() => {
		const kept = new Set(pKept);
		const sum = tempProb.reduce((acc, p, i) => acc + (kept.has(i) ? p : 0), 0) || 1;
		return tempProb.map((p, i) => (kept.has(i) ? p / sum : 0));
	})();

	const pseudoRand = (n: number) => {
		const x = Math.sin((n + 1) * 12.9898 + 4.1414) * 43758.5453;
		return x - Math.floor(x);
	};
	$: u = pseudoRand(frame);
	$: sampledIndex = (() => {
		let acc = 0;
		let last = -1;
		for (let i = 0; i < CANDS.length; i++) {
			const p = finalProbs[i];
			if (p <= 0) continue;
			last = i;
			if (u < acc + p) return i;
			acc += p;
		}
		return last;
	})();
	$: sampledRange = (() => {
		let acc = 0;
		for (let i = 0; i < CANDS.length; i++) {
			const p = finalProbs[i];
			if (p <= 0) continue;
			if (i === sampledIndex) return { start: acc, end: acc + p };
			acc += p;
		}
		return { start: 0, end: 0 };
	})();
	$: segments = (() => {
		let acc = 0;
		return CANDS.map((c, i) => {
			const p = finalProbs[i];
			const seg = { word: c.word, prob: p, start: acc, end: acc + p };
			acc += p;
			return seg;
		});
	})();

	const tempDists = TEMP_COMPARE.map((T) => {
		const probs = softmaxAt(
			CANDS.map((c) => c.logit),
			T
		);
		const maxP = Math.max(...probs);
		return { T, probs, maxP };
	});

	const pct = (p: number) => `${(p * 100).toFixed(1)}%`;
	const pctWidth = (p: number) => `${Math.min(100, p * 100)}%`;
	const statusOf = (i: number) => {
		if (finalProbs[i] > 0) return '保留';
		if (afterK[i] > 0) return 'top-p 截断';
		return 'top-k 截断';
	};
	const applyPreset = (t: number, k: number, p: number) => {
		temperature = t;
		topK = k;
		topP = p;
	};
	const isPreset = (t: number, k: number, p: number) =>
		Math.abs(temperature - t) < 0.001 && topK === k && Math.abs(topP - p) < 0.001;

	$: beamStep = frame % 3;
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互实验 · 选出下一个词元</div>
			<h4>从 logits 到下一个词：温度、Top-k / Top-p 与采样</h4>
		</div>
		<div class="dims-badge">示例词表 6 项（实际 151,936）</div>
	</div>

	<div class="stage-tabs">
		{#each STAGES as s, i}
			<button class="stage-tab" class:active={stage === i} on:click={() => (stage = i)}>
				<span class="stage-num">{i + 1}</span>
				<span>{s.label}</span>
			</button>
		{/each}
	</div>

	<div class="stage-panel">
		<div class="stage-formula">
			<Katex displayMode math={STAGES[stage].formula} />
		</div>

		{#if stage === 0}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>交互演示</span>
					<span class="anim-subtitle">提示词：「今天天气很好，我们一起去」→ 候选词分布</span>
					<button class="anim-replay" on:click={() => (frame += 1)}>再次采样</button>
				</div>

				<div class="sampling-controls">
					<div class="control-block">
						<label>
							<span>温度 T</span>
							<strong>{temperature.toFixed(1)}</strong>
							<input type="range" min="0.2" max="2" step="0.1" bind:value={temperature} />
						</label>
						<label>
							<span>Top-k</span>
							<strong>{topK}</strong>
							<input type="range" min="1" max="6" step="1" bind:value={topK} />
						</label>
						<label>
							<span>Top-p</span>
							<strong>{topP.toFixed(2)}</strong>
							<input type="range" min="0.5" max="1" step="0.05" bind:value={topP} />
						</label>
					</div>
					<div class="preset-row">
						{#each PRESETS as p}
							<button
								class="preset-btn"
								class:active={isPreset(p.t, p.k, p.p)}
								on:click={() => applyPreset(p.t, p.k, p.p)}
							>
								{p.label}
							</button>
						{/each}
					</div>
				</div>

				<div class="cand-table">
					<div class="cand-head">
						<span>候选词</span>
						<span>logit z</span>
						<span class="bar-head">概率（浅：温度后 / 深：过滤并重归一化）</span>
						<span>状态</span>
					</div>
					{#each CANDS as c, i}
						<div class="cand-row" class:cut={finalProbs[i] === 0} class:sampled={i === sampledIndex}>
							<span class="cand-word" class:pick={i === sampledIndex}>
								{c.word}
								{#if i === sampledIndex}<em>← 采中</em>{/if}
							</span>
							<span class="logit-val">{c.logit.toFixed(1)}</span>
							<div class="prob-cell">
								<div class="prob-track">
									<i class="ghost" style={`width:${pctWidth(tempProb[i])}`}></i>
									<i class="fill" style={`width:${pctWidth(finalProbs[i])}`}></i>
								</div>
								<span class="prob-num">{pct(tempProb[i])}</span>
								<span class="prob-final" class:zero={finalProbs[i] === 0}>
									{finalProbs[i] === 0 ? '0%' : pct(finalProbs[i])}
								</span>
							</div>
							<span class="status-pill" class:kept={finalProbs[i] > 0} class:cut={finalProbs[i] === 0}>
								{statusOf(i)}
							</span>
						</div>
					{/each}
				</div>

				<div class="sample-ruler-wrap">
					<div class="ruler-head">
						<span>按最终概率划分的累积区间，用随机数 u 投点</span>
						<strong>u = {u.toFixed(3)}</strong>
					</div>
					<div class="sample-ruler">
						{#each segments as seg}
							{#if seg.prob > 0}
								<div
									class="ruler-seg"
									class:pick={seg.word === CANDS[sampledIndex]?.word}
									style={`width:${seg.prob * 100}%`}
									title={`${seg.word}：${(seg.prob * 100).toFixed(1)}%`}
								>
									{#if seg.prob > 0.09}<span>{seg.word}</span>{/if}
								</div>
							{/if}
						{/each}
						<span class="u-marker" style={`left:${Math.min(99.2, u * 100)}%`}>▼</span>
					</div>
					<div class="sample-result">
						{#if sampledIndex >= 0}
							u = {u.toFixed(3)} 落在「{CANDS[sampledIndex].word}」的区间 [{sampledRange.start.toFixed(3)},
							{sampledRange.end.toFixed(3)})，本次选出 <strong>「{CANDS[sampledIndex].word}」</strong>，最终概率
							{pct(finalProbs[sampledIndex])}。
						{/if}
					</div>
				</div>

				<div class="insight">
					<strong>流程说明：</strong>
					线性层先给词表中每个词元打一个未归一化的分数 logit z；除以温度 T 后做 softmax 得到概率；Top-k 只保留概率最高的 k
					个，Top-p 再按累计概率从高到低保留到阈值 p 为止；剩下的候选重新归一化使概率和为 1，最后用随机数 u
					按概率区间抽样。同一个 u 在分布不同时会落到不同候选，所以调参后采样结果会变化。
				</div>
			</div>
		{:else if stage === 1}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>对比图例</span>
					<span class="anim-subtitle">同一组 logits 在不同温度下的 softmax 概率（未做 top-k / top-p 截断）</span>
				</div>
				<div class="temp-grid">
					{#each tempDists as d}
						<div class="temp-panel" class:hot={d.T > 1} class:cold={d.T < 1}>
							<div class="temp-head">
								<span>T = {d.T.toFixed(1)}</span>
								<small>
									{d.T < 0.5 ? '更确定，接近贪心' : d.T === 1 ? '原始分布' : '更随机、更平坦'}
								</small>
							</div>
							{#each CANDS as c, i}
								<div class="temp-row">
									<span class="t-word">{c.word}</span>
									<div class="t-track">
										<i style={`width:${(d.probs[i] / d.maxP) * 100}%`}></i>
									</div>
									<span class="t-num">{pct(d.probs[i])}</span>
								</div>
							{/each}
							<div class="temp-foot">
								最高项：{CANDS[0].word} {pct(d.probs[0])}，次高项：{CANDS[1].word} {pct(d.probs[1])}
							</div>
						</div>
					{/each}
				</div>
				<div class="insight">
					<strong>温度如何改变形状：</strong>
					softmax 对 logit 差距做指数放大。T &lt; 1 时差距被放大，最高项概率接近 1，输出更稳定但更单调；T &gt; 1
					时差距被压小，原本很低的候选也获得更多概率，输出更多样但更容易跑题。温度只是调整分布，不会改变 logits 的相对大小顺序。
				</div>
			</div>
		{:else}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">贪心每一步只留 1 条；Beam Search 同时保留 B = 2 条候选路径</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="beam-steps">
					<span class="beam-dot" class:active={beamStep === 0}>第 1 步：扩展首词并保留 top 2</span>
					<span class="beam-arrow">→</span>
					<span class="beam-dot" class:active={beamStep === 1}>第 2 步：各路径继续扩展</span>
					<span class="beam-arrow">→</span>
					<span class="beam-dot" class:active={beamStep === 2}>按累计概率重排，保留最终 2 条</span>
				</div>
				<div class="beam-layout">
					<div class="beam-col prompt-col">
						<span class="col-label">输入</span>
						<div class="prompt-box">今天天气很好，<br />我们一起去</div>
						<div class="greedy-box">
							<span>贪心路径</span>
							<strong>公园 → 散步</strong>
							<small>每步只取当前第 1 名，共 0.42 × 0.50 = 0.210</small>
						</div>
					</div>
					<span class="beam-arrow">→</span>
					<div class="beam-col">
						<span class="col-label">第 1 步候选（保留 2 条）</span>
						{#each BEAM_L1 as item}
							<div class="beam-chip" class:keep={item.keep} class:drop={!item.keep}>
								<span>{item.text}</span>
								<strong>{pct(item.p)}</strong>
							</div>
						{/each}
					</div>
					<span class="beam-arrow">→</span>
					<div class="beam-col level2" class:pending={beamStep === 0}>
						<span class="col-label">第 2 步扩展，按累计概率排序</span>
						{#each BEAM_L2 as item}
							<div
								class="beam-chip path"
								class:keep={item.keep && beamStep >= 1}
								class:final={item.keep && beamStep === 2}
								class:drop={!item.keep}
							>
								<span>{item.path}</span>
								<strong>{pct(item.p)}</strong>
							</div>
						{/each}
					</div>
				</div>
				<div class="insight">
					<strong>如何理解：</strong>
					贪心解码每一步只选当前概率最大的词元，计算最省，但局部最优不一定带来整句最优：第一步的次优词可能接上概率很高的后续词，整条路径反而更好。Beam
					Search 每一步保留累计概率最高的 B 条前缀，用更多计算换取更稳的序列结果，常用于翻译、摘要等需要贴近参考答案的任务；开放式对话更常用温度采样。
					上例是便于手算的玩具概率，两条路径恰好一致；实际序列中两者可能分叉。
				</div>
			</div>
		{/if}
	</div>

	<div class="controls">
		<button class="ctrl-btn" on:click={() => (stage = Math.max(0, stage - 1))} disabled={stage === 0}>上一步</button>
		<button
			class="ctrl-btn primary"
			on:click={() => (stage = Math.min(STAGES.length - 1, stage + 1))}
			disabled={stage === STAGES.length - 1}>下一步</button
		>
		<span class="ctrl-hint">第 1 个步骤可拖动温度、Top-k、Top-p 滑块并观察采样结果。</span>
	</div>

	<div class="footnote">
		真实 Qwen2.5 每步会对全部 151,936 个词元计算 logits，并用 top-k / top-p 等策略选出下一个词元；生成后把它接到输入末尾，再重复这一过程。
	</div>
</div>

<style lang="scss">
	.lab-card {
		margin: 1rem 0 1.4rem;
		padding: 1rem 1.1rem 0.9rem;
		border: 1px solid rgba(37, 99, 235, 0.2);
		border-radius: 0.65rem;
		background: linear-gradient(180deg, rgba(239, 246, 255, 0.72), rgba(255, 255, 255, 0.96));
		box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
	}
	.lab-head {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 0.8rem;
		margin-bottom: 0.65rem;
		h4 {
			padding: 0;
			margin: 0.1rem 0 0;
			font-size: 1.08rem;
			font-weight: 600;
			color: theme('colors.gray.800');
		}
	}
	.lab-kicker {
		font-size: 0.72rem;
		letter-spacing: 0.04em;
		color: theme('colors.blue.600');
		font-weight: 600;
	}
	.dims-badge {
		flex-shrink: 0;
		display: inline-flex;
		align-items: center;
		padding: 0.25rem 0.55rem;
		border-radius: 999px;
		background: rgba(37, 99, 235, 0.1);
		color: theme('colors.blue.700');
		font-size: 0.72rem;
		font-weight: 600;
		white-space: nowrap;
	}
	.stage-tabs {
		display: flex;
		gap: 0.3rem;
		margin-top: 0.6rem;
		overflow-x: auto;
		padding-bottom: 0.15rem;
	}
	.stage-tab {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		flex-shrink: 0;
		padding: 0.26rem 0.55rem;
		border-radius: 999px;
		border: 1px solid theme('colors.gray.200');
		background: rgba(255, 255, 255, 0.7);
		color: theme('colors.gray.500');
		font-size: 0.74rem;
		font-weight: 500;
		transition: all 0.15s;
		.stage-num {
			display: inline-flex;
			align-items: center;
			justify-content: center;
			width: 1.05rem;
			height: 1.05rem;
			border-radius: 50%;
			background: theme('colors.gray.200');
			color: theme('colors.gray.600');
			font-size: 0.64rem;
			font-weight: 700;
		}
		&:hover {
			border-color: theme('colors.blue.300');
			color: theme('colors.blue.600');
		}
		&.active {
			background: rgba(37, 99, 235, 0.1);
			border-color: rgba(37, 99, 235, 0.4);
			color: theme('colors.blue.700');
			.stage-num {
				background: theme('colors.blue.600');
				color: #fff;
			}
		}
	}
	.stage-panel {
		margin-top: 0.55rem;
		padding: 0.75rem 0.8rem 0.7rem;
		border-radius: 0.55rem;
		background: rgba(255, 255, 255, 0.86);
		border: 1px solid theme('colors.gray.200');
	}
	.stage-formula {
		display: flex;
		justify-content: center;
		overflow-x: auto;
		padding: 0.05rem 0 0.15rem;
		color: theme('colors.gray.800');
		:global(.katex-display) {
			margin: 0.22rem 0;
		}
	}
	.anim-panel {
		margin: 0.45rem 0 0;
		padding: 0.55rem 0.65rem 0.6rem;
		border: 1px dashed rgba(37, 99, 235, 0.28);
		border-radius: 0.55rem;
		background: linear-gradient(135deg, rgba(239, 246, 255, 0.82), rgba(255, 255, 255, 0.92));
	}
	.anim-head {
		display: flex;
		align-items: center;
		gap: 0.5rem;
		margin-bottom: 0.5rem;
		font-size: 0.72rem;
	}
	.anim-title {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		font-weight: 700;
		color: theme('colors.blue.700');
	}
	.live-dot {
		width: 0.42rem;
		height: 0.42rem;
		border-radius: 999px;
		background: theme('colors.blue.500');
		animation: livePulse 1.5s ease-in-out infinite;
	}
	.anim-subtitle {
		color: theme('colors.gray.600');
		font-weight: 500;
	}
	.anim-replay {
		margin-left: auto;
		padding: 0.1rem 0.45rem;
		border: 1px solid rgba(37, 99, 235, 0.28);
		border-radius: 999px;
		background: rgba(255, 255, 255, 0.85);
		color: theme('colors.blue.700');
		font-size: 0.65rem;
		font-weight: 600;
		cursor: pointer;
		&:hover {
			background: rgba(37, 99, 235, 0.1);
		}
	}
	.sampling-controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.45rem;
		margin-bottom: 0.55rem;
	}
	.control-block {
		display: flex;
		flex-wrap: wrap;
		flex: 1;
		gap: 0.4rem;
		label {
			flex: 1 1 7.2rem;
			min-width: 6.8rem;
			display: flex;
			flex-direction: column;
			gap: 0.08rem;
			padding: 0.3rem 0.42rem;
			border: 1px solid theme('colors.gray.200');
			border-radius: 0.4rem;
			background: rgba(255, 255, 255, 0.82);
			font-size: 0.64rem;
			color: theme('colors.gray.500');
		}
		strong {
			font-size: 0.84rem;
			color: theme('colors.blue.700');
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		}
		input[type='range'] {
			width: 100%;
			accent-color: #2563eb;
			margin: 0.08rem 0 0;
		}
	}
	.preset-row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem;
	}
	.preset-btn {
		padding: 0.18rem 0.48rem;
		border-radius: 999px;
		border: 1px solid theme('colors.gray.200');
		background: #fff;
		color: theme('colors.gray.600');
		font-size: 0.65rem;
		cursor: pointer;
		&:hover {
			border-color: theme('colors.blue.300');
			color: theme('colors.blue.700');
		}
		&.active {
			background: rgba(37, 99, 235, 0.1);
			border-color: rgba(37, 99, 235, 0.4);
			color: theme('colors.blue.700');
			font-weight: 600;
		}
	}
	.cand-table {
		display: flex;
		flex-direction: column;
		gap: 0.22rem;
	}
	.cand-head {
		display: grid;
		grid-template-columns: 5.4rem 3.2rem minmax(0, 1fr) 5.2rem;
		gap: 0.4rem;
		padding: 0 0.35rem;
		font-size: 0.6rem;
		font-weight: 600;
		color: theme('colors.gray.400');
		.bar-head {
			text-align: left;
		}
	}
	.cand-row {
		display: grid;
		grid-template-columns: 5.4rem 3.2rem minmax(0, 1fr) 5.2rem;
		align-items: center;
		gap: 0.4rem;
		padding: 0.24rem 0.35rem;
		border: 1px solid rgba(148, 163, 184, 0.18);
		border-radius: 0.38rem;
		background: rgba(255, 255, 255, 0.76);
		transition: all 0.25s;
		&.cut {
			opacity: 0.55;
			background: rgba(248, 250, 252, 0.65);
		}
		&.sampled {
			opacity: 1;
			border-color: rgba(37, 99, 235, 0.55);
			background: rgba(239, 246, 255, 0.92);
			box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12);
		}
	}
	.cand-word {
		font-size: 0.74rem;
		font-weight: 600;
		color: theme('colors.gray.700');
		white-space: nowrap;
		em {
			display: inline-block;
			margin-left: 0.18rem;
			font-style: normal;
			font-size: 0.56rem;
			color: theme('colors.blue.700');
			font-weight: 700;
		}
		&.pick {
			color: theme('colors.blue.700');
		}
	}
	.logit-val {
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.7rem;
		color: theme('colors.gray.600');
	}
	.prob-cell {
		display: grid;
		grid-template-columns: minmax(0, 1fr) 2.9rem 2.9rem;
		align-items: center;
		gap: 0.32rem;
	}
	.prob-track {
		position: relative;
		height: 0.56rem;
		border-radius: 999px;
		background: rgba(148, 163, 184, 0.16);
		overflow: hidden;
		i {
			position: absolute;
			left: 0;
			top: 0;
			bottom: 0;
			border-radius: 999px;
			transition: width 0.3s ease;
		}
		.ghost {
			background: rgba(96, 165, 250, 0.45);
		}
		.fill {
			background: linear-gradient(90deg, #3b82f6, #1d4ed8);
		}
	}
	.prob-num {
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.64rem;
		color: theme('colors.gray.500');
		text-align: right;
	}
	.prob-final {
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.66rem;
		font-weight: 700;
		color: theme('colors.blue.700');
		text-align: right;
		&.zero {
			color: theme('colors.gray.400');
			font-weight: 500;
		}
	}
	.status-pill {
		justify-self: start;
		padding: 0.1rem 0.34rem;
		border-radius: 999px;
		font-size: 0.58rem;
		font-weight: 600;
		white-space: nowrap;
		&.kept {
			background: rgba(16, 185, 129, 0.12);
			color: theme('colors.emerald.700');
		}
		&.cut {
			background: rgba(239, 68, 68, 0.09);
			color: theme('colors.red.600');
		}
	}
	.sample-ruler-wrap {
		margin-top: 0.5rem;
		padding: 0.45rem 0.5rem 0.48rem;
		border: 1px solid rgba(37, 99, 235, 0.18);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.82);
	}
	.ruler-head {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 0.5rem;
		margin-bottom: 0.3rem;
		font-size: 0.64rem;
		color: theme('colors.gray.500');
		strong {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.72rem;
			color: theme('colors.blue.700');
			white-space: nowrap;
		}
	}
	.sample-ruler {
		position: relative;
		display: flex;
		height: 1.3rem;
		border-radius: 0.35rem;
		overflow: visible;
		background: rgba(148, 163, 184, 0.14);
	}
	.ruler-seg {
		display: flex;
		align-items: center;
		justify-content: center;
		height: 100%;
		overflow: hidden;
		background: rgba(96, 165, 250, 0.55);
		border-right: 1px solid rgba(255, 255, 255, 0.75);
		font-size: 0.56rem;
		font-weight: 700;
		color: #fff;
		transition: width 0.3s ease, background 0.25s;
		&:first-child {
			border-top-left-radius: 0.35rem;
			border-bottom-left-radius: 0.35rem;
		}
		&:last-of-type {
			border-top-right-radius: 0.35rem;
			border-bottom-right-radius: 0.35rem;
		}
		&.pick {
			background: #2563eb;
		}
		span {
			white-space: nowrap;
			overflow: hidden;
			padding: 0 0.15rem;
		}
	}
	.u-marker {
		position: absolute;
		top: -0.72rem;
		transform: translateX(-50%);
		font-size: 0.72rem;
		line-height: 1;
		color: #dc2626;
		transition: left 0.35s ease;
		pointer-events: none;
	}
	.sample-result {
		margin-top: 0.28rem;
		font-size: 0.68rem;
		line-height: 1.5;
		color: theme('colors.gray.600');
		strong {
			color: theme('colors.blue.700');
		}
	}
	.insight {
		margin-top: 0.55rem;
		padding: 0.5rem 0.65rem;
		border-radius: 0.4rem;
		border-left: 3px solid theme('colors.blue.400');
		background: rgba(37, 99, 235, 0.055);
		font-size: 0.78rem;
		line-height: 1.65;
		color: theme('colors.gray.600');
		strong {
			color: theme('colors.blue.700');
		}
	}
	.temp-grid {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.45rem;
	}
	.temp-panel {
		padding: 0.42rem 0.45rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.45rem;
		background: rgba(255, 255, 255, 0.8);
		&.cold {
			border-color: rgba(37, 99, 235, 0.24);
		}
		&.hot {
			border-color: rgba(217, 119, 6, 0.28);
		}
	}
	.temp-head {
		display: flex;
		flex-direction: column;
		gap: 0.04rem;
		margin-bottom: 0.32rem;
		span {
			font-size: 0.76rem;
			font-weight: 700;
			color: theme('colors.gray.700');
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		}
		small {
			font-size: 0.58rem;
			color: theme('colors.gray.500');
		}
	}
	.temp-row {
		display: grid;
		grid-template-columns: 2.2rem minmax(0, 1fr) 2.6rem;
		align-items: center;
		gap: 0.28rem;
		margin-bottom: 0.2rem;
		.t-word {
			font-size: 0.64rem;
			color: theme('colors.gray.600');
			font-weight: 600;
		}
		.t-track {
			height: 0.42rem;
			border-radius: 999px;
			background: rgba(148, 163, 184, 0.16);
			overflow: hidden;
			i {
				display: block;
				height: 100%;
				border-radius: 999px;
				background: linear-gradient(90deg, #60a5fa, #2563eb);
				transition: width 0.3s;
			}
		}
		.t-num {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.58rem;
			color: theme('colors.gray.600');
			text-align: right;
		}
	}
	.temp-foot {
		margin-top: 0.32rem;
		padding-top: 0.28rem;
		border-top: 1px dashed theme('colors.gray.200');
		font-size: 0.58rem;
		line-height: 1.45;
		color: theme('colors.gray.500');
	}
	.beam-steps {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.28rem;
		margin-bottom: 0.45rem;
	}
	.beam-dot {
		padding: 0.2rem 0.42rem;
		border-radius: 999px;
		border: 1px solid theme('colors.gray.200');
		background: rgba(255, 255, 255, 0.75);
		font-size: 0.62rem;
		color: theme('colors.gray.500');
		transition: all 0.25s;
		&.active {
			background: rgba(37, 99, 235, 0.1);
			border-color: rgba(37, 99, 235, 0.42);
			color: theme('colors.blue.700');
			font-weight: 600;
		}
	}
	.beam-arrow {
		font-size: 0.66rem;
		color: theme('colors.gray.400');
	}
	.beam-layout {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		gap: 0.4rem;
	}
	.beam-col {
		flex: 1;
		min-width: 11rem;
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		padding: 0.42rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.78);
		&.pending {
			opacity: 0.45;
		}
	}
	.prompt-col {
		flex: 0.8;
		min-width: 10rem;
	}
	.col-label {
		font-size: 0.62rem;
		font-weight: 700;
		color: theme('colors.gray.500');
		margin-bottom: 0.08rem;
	}
	.prompt-box {
		padding: 0.4rem 0.45rem;
		border-radius: 0.36rem;
		background: rgba(37, 99, 235, 0.08);
		font-size: 0.7rem;
		line-height: 1.55;
		color: theme('colors.blue.800');
		font-weight: 600;
		text-align: center;
	}
	.greedy-box {
		display: flex;
		flex-direction: column;
		gap: 0.08rem;
		margin-top: 0.15rem;
		padding: 0.35rem 0.4rem;
		border-radius: 0.36rem;
		border: 1px dashed rgba(124, 58, 237, 0.28);
		background: rgba(245, 243, 255, 0.65);
		span {
			font-size: 0.58rem;
			color: theme('colors.violet.600');
			font-weight: 700;
		}
		strong {
			font-size: 0.72rem;
			color: theme('colors.violet.800');
		}
		small {
			font-size: 0.56rem;
			line-height: 1.4;
			color: theme('colors.gray.500');
		}
	}
	.beam-chip {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 0.35rem;
		padding: 0.28rem 0.38rem;
		border: 1px solid rgba(148, 163, 184, 0.2);
		border-radius: 0.34rem;
		background: rgba(255, 255, 255, 0.78);
		font-size: 0.68rem;
		color: theme('colors.gray.600');
		opacity: 0.55;
		transition: all 0.25s;
		strong {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.6rem;
		}
		&.keep {
			opacity: 1;
			border-color: rgba(37, 99, 235, 0.32);
			background: rgba(239, 246, 255, 0.85);
		}
		&.drop {
			opacity: 0.42;
			text-decoration: line-through;
			text-decoration-color: rgba(148, 163, 184, 0.8);
		}
		&.final {
			border-color: rgba(37, 99, 235, 0.6);
			box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12);
			strong {
				color: theme('colors.blue.700');
			}
		}
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem;
		margin-top: 0.65rem;
	}
	.ctrl-btn {
		padding: 0.28rem 0.65rem;
		border-radius: 0.4rem;
		border: 1px solid theme('colors.gray.300');
		background: #fff;
		color: theme('colors.gray.600');
		font-size: 0.78rem;
		font-weight: 500;
		transition: all 0.15s;
		&:hover:not(:disabled) {
			border-color: theme('colors.blue.400');
			color: theme('colors.blue.700');
		}
		&:disabled {
			opacity: 0.4;
			cursor: not-allowed;
		}
		&.primary {
			background: theme('colors.blue.600');
			border-color: theme('colors.blue.600');
			color: #fff;
			&:hover:not(:disabled) {
				background: theme('colors.blue.700');
				color: #fff;
			}
		}
	}
	.ctrl-hint {
		margin-left: auto;
		font-size: 0.7rem;
		color: theme('colors.gray.400');
	}
	.footnote {
		margin-top: 0.5rem;
		font-size: 0.68rem;
		line-height: 1.55;
		color: theme('colors.gray.400');
	}
	@keyframes livePulse {
		0%,
		100% {
			box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.4);
			opacity: 1;
		}
		50% {
			box-shadow: 0 0 0 5px rgba(37, 99, 235, 0);
			opacity: 0.55;
		}
	}
	@media (max-width: 720px) {
		.lab-head {
			flex-direction: column;
		}
		.ctrl-hint {
			margin-left: 0;
			width: 100%;
		}
		.temp-grid {
			grid-template-columns: 1fr;
		}
		.cand-head {
			display: none;
		}
		.cand-row {
			grid-template-columns: 4.6rem 2.6rem minmax(0, 1fr);
		}
		.status-pill {
			grid-column: 1 / -1;
			justify-self: end;
		}
	}
</style>
