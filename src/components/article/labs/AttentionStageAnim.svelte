<script lang="ts">
	import { onDestroy, onMount } from 'svelte';

	type Mat = number[][];

	export let stage: number;
	export let headIdx: number;
	export let causal: boolean;
	export let tokens: string[];
	export let x: Mat;
	export let head: { name: string; wq: Mat; wk: Mat; wv: Mat };
	export let current: {
		q: Mat;
		k: Mat;
		v: Mat;
		scores: Mat;
		maskedScores: Mat;
		attn: Mat;
		out: Mat;
	};
	export let allHeads: Array<{ out: Mat; attn: Mat }>;

	const CYCLE = [4, 4, 4, 4, 5, 5];
	const STAGE_TITLES = [
		'逐行投影：X → Q / K / V',
		'逐个 Key：点积 → 缩放',
		'逐行检查：未来词元被遮住',
		'一行分数：取指数 → 归一化',
		'逐项累加：权重 × Value',
		'多头输出：依次横向拼接'
	];
	const HEAD_COLORS = ['#3b82f6', '#8b5cf6', '#f59e0b'];
	const ROW_IDX = 2;

	const INTERVAL = 1500;
	let frame = 0;
	let timer: ReturnType<typeof setInterval> | undefined;

	onMount(() => {
		timer = setInterval(() => {
			frame += 1;
		}, INTERVAL);
	});

	onDestroy(() => {
		if (timer) clearInterval(timer);
	});

	let prevKey = '';
	$: key = `${stage}|${headIdx}|${causal}`;
	$: if (key !== prevKey) {
		prevKey = key;
		frame = 0;
	}
	$: phase = frame % (CYCLE[stage] ?? 3);

	const fmt = (value: number, digits = 2) => {
		if (!Number.isFinite(value)) return '−∞';
		const rounded = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
		return rounded.toFixed(digits);
	};
	const fmtExp = (value: number) => {
		if (value === 0) return '0';
		if (value >= 100) return value.toFixed(0);
		if (value >= 10) return value.toFixed(1);
		return value.toFixed(2);
	};
	const vecText = (values: number[]) => `[${values.map((v) => fmt(v)).join(', ')}]`;

	// Stage 0: QKV projection
	$: tokIdx = Math.min(phase, tokens.length - 1);
	$: qkvInput = x[tokIdx];
	$: qkvLanes = [
		{ key: 'q', title: 'Q', op: '× Wq', values: current.q[tokIdx] },
		{ key: 'k', title: 'K', op: '× Wk', values: current.k[tokIdx] },
		{ key: 'v', title: 'V', op: '× Wv', values: current.v[tokIdx] }
	];

	// Stage 1: scaled dot product
	$: queryIdx = ROW_IDX;
	$: keyIdx = Math.min(phase, tokens.length - 1);
	$: qVec = current.q[queryIdx];
	$: kVec = current.k[keyIdx];
	$: rawDot = qVec[0] * kVec[0] + qVec[1] * kVec[1];
	$: scoreVal = current.scores[queryIdx][keyIdx];
	$: maxScoreAbs = Math.max(0.001, ...current.scores[queryIdx].map((v) => Math.abs(v)));
	$: scoreBarWidth = (value: number) => {
		if (!Number.isFinite(value)) return 0;
		return Math.max(5, Math.min(100, (Math.abs(value) / maxScoreAbs) * 100));
	};

	// Stage 2: causal mask
	$: maskRow = Math.min(phase, tokens.length - 1);

	// Stage 3: softmax
	$: softPhase = Math.min(phase, 2);
	$: softRaw = current.maskedScores[ROW_IDX];
	$: softExp = softRaw.map((value) => (Number.isFinite(value) ? Math.exp(value) : 0));
	$: softProb = current.attn[ROW_IDX];
	$: softMaxExp = Math.max(0.001, ...softExp);
	$: softExpSum = softExp.reduce((sum, value) => sum + value, 0);
	$: softRawMaxAbs = Math.max(
		0.001,
		...softRaw.filter((value) => Number.isFinite(value)).map((value) => Math.abs(value))
	);
	$: softItems = tokens.map((token, j) => {
		if (softPhase === 0) {
			const raw = softRaw[j];
			const finite = Number.isFinite(raw);
			return {
				token,
				kind: finite ? (raw < 0 ? 'raw neg' : 'raw') : 'blocked',
				width: finite ? Math.max(5, (Math.abs(raw) / softRawMaxAbs) * 100) : 0,
				display: finite ? fmt(raw) : '−∞'
			};
		}
		if (softPhase === 1) {
			const exp = softExp[j];
			return {
				token,
				kind: 'exp',
				width: exp > 0 ? Math.max(5, (exp / softMaxExp) * 100) : 0,
				display: fmtExp(exp)
			};
		}
		const prob = softProb[j];
		return {
			token,
			kind: 'prob',
			width: prob > 0 ? Math.max(5, prob * 100) : 0,
			display: prob === 0 ? '0%' : `${(prob * 100).toFixed(1)}%`
		};
	});
	$: softFooter =
		softPhase === 0
			? `掩码后的第 ${ROW_IDX + 1} 行分数`
			: softPhase === 1
				? `指数之和 Σe^ŝ = ${fmtExp(softExpSum)}`
				: '归一化后：ΣA = 1.00';

	// Stage 4: weighted sum
	$: wsStep = Math.min(phase, tokens.length - 1);
	$: wsComplete = phase >= tokens.length;
	$: wsWeights = current.attn[ROW_IDX];
	$: wsPartial = [0, 1].map((dim) =>
		tokens.reduce((sum, _, k) => {
			const included = k <= wsStep;
			return included ? sum + current.v[k][dim] * wsWeights[k] : sum;
		}, 0)
	);

	// Stage 5: multi-head concatenation
	$: concatBuilt = Math.min(phase + 1, allHeads.length);
	$: concatComplete = phase >= allHeads.length;
	$: concatRow = allHeads.flatMap((h) => h.out[ROW_IDX]);
</script>

<div class="anim-panel">
	<div class="anim-head">
		<span class="anim-title"><span class="live-dot"></span>动画演示</span>
		<span class="anim-subtitle">{STAGE_TITLES[stage]}</span>
		<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
	</div>

	{#if stage === 0}
		<div class="anim-body qkv-anim">
			<div class="qkv-flow">
				<div class="qkv-input">
					<span class="anim-mini-label">当前行 {tokIdx + 1} / {tokens.length}</span>
					<strong>{tokens[tokIdx]}</strong>
					<code>X = {vecText(qkvInput)}</code>
				</div>
				<div class="qkv-lanes">
					{#each qkvLanes as lane (lane.key)}
						<div class="qkv-lane {lane.key}">
							<span class="qkv-op">{lane.op}</span>
							<span class="flow-track">
								<span class="flow-dot"></span>
							</span>
							<div class="vec-node {lane.key}">
								<span>{lane.title}[{tokIdx + 1}]</span>
								<code>{vecText(lane.values)}</code>
							</div>
						</div>
					{/each}
				</div>
			</div>
			<p class="anim-caption">
				依次取 X 的每一行，分别乘以 <code>Wq / Wk / Wv</code>，得到该词元的 Q、K、V 向量；切换注意力头时，权重矩阵和投影结果会同步变化。
			</p>
		</div>
	{:else if stage === 1}
		<div class="anim-body dot-anim">
			<div class="dot-flow">
				<div class="vec-node q">
					<span>Q({tokens[queryIdx]})</span>
					<code>{vecText(qVec)}</code>
				</div>
				<div class="dot-center">
					<div class="pair-products">
						{#each [0, 1] as d}
							<span class="mul-pair">
								<span class="q-val">{fmt(qVec[d])}</span>
								<span class="mul-sign">×</span>
								<span class="k-val">{fmt(kVec[d])}</span>
							</span>
							{#if d === 0}<span class="plus-sign">+</span>{/if}
						{/each}
					</div>
					<div class="flow-track wide">
						<span class="flow-dot"></span>
					</div>
					<div class="calc-pill">
						点积 {fmt(rawDot)} ÷ √2 ≈ <strong>{fmt(scoreVal)}</strong>
					</div>
				</div>
				<div class="vec-node k">
					<span>K({tokens[keyIdx]})</span>
					<code>{vecText(kVec)}</code>
				</div>
			</div>
			<div class="score-bars">
				{#each tokens as tok, j}
					{@const val = current.scores[queryIdx][j]}
					<div class="score-bar-row" class:active={j === keyIdx}>
						<span class="score-token">{tok}</span>
						<div class="score-track">
							<span class="score-fill" class:neg={val < 0} style={`width:${scoreBarWidth(val)}%`}></span>
						</div>
						<strong>{fmt(val)}</strong>
					</div>
				{/each}
			</div>
			<p class="anim-caption">
				Q「{tokens[queryIdx]}」依次和每个 Key 做点积，再除以 <code>√d_k ≈ 1.414</code> 缩放；分数越大，表示 Query 与该 Key 越匹配。
			</p>
		</div>
	{:else if stage === 2}
		<div class="anim-body mask-anim">
			<div class="mask-grid-wrap">
				<div class="mask-grid">
					<div class="mask-corner">Q ↓ / K →</div>
					{#each tokens as token}
						<div class="mask-colhead">{token}</div>
					{/each}
					{#each tokens as rowToken, i}
						<div class="mask-rowhead">{rowToken}</div>
						{#each tokens as _, j}
							{@const blocked = causal && j > i}
							{@const activeRow = i === maskRow}
							<div
								class="mask-cell"
								class:blocked
								class:active-row={activeRow}
								class:focus-blocked={activeRow && blocked}
							>
								{blocked ? '−∞' : fmt(current.maskedScores[i][j])}
							</div>
						{/each}
					{/each}
				</div>
			</div>
			<div class="mask-side">
				<div class="mask-row-label">
					第 {maskRow + 1} 行 · Query「{tokens[maskRow]}」
				</div>
				<div class="mask-tokens">
					{#each tokens as tok, j}
						{@const blocked = causal && j > maskRow}
						<div class="mask-token" class:query={j === maskRow} class:blocked class:visible={!blocked}>
							<span>{tok}</span>
							<small>
								{blocked ? '未来 · 遮住' : j === maskRow ? '自己 · 可见' : '前文 · 可见'}
							</small>
						</div>
					{/each}
				</div>
				<p class="mask-msg">
					{causal
						? maskRow === tokens.length - 1
							? `「${tokens[maskRow]}」位于最后，全部 ${tokens.length} 个词元都可见，没有未来词元需要遮挡。`
							: `「${tokens[maskRow]}」只能读取 ${tokens.slice(0, maskRow + 1).join('、')}，后面的 ${tokens.slice(maskRow + 1).join('、')} 被遮为 −∞。`
						: '掩码关闭：每个词元都能看到全部词元，双向注意力可见完整上下文。'}
				</p>
			</div>
		</div>
		<p class="anim-caption">因果掩码只遮住「未来」：第 1 行只能看 1 个词元，第 2 行看 2 个，第 3 行看全部 3 个；保证生成时不会偷看答案。</p>
	{:else if stage === 3}
		<div class="anim-body softmax-anim">
			<div class="soft-phase-row">
				{#each ['① 原始分数 Ŝ', '② 取指数 e^Ŝ', '③ 归一化 A'] as label, i}
					<div class="soft-phase" class:active={softPhase === i} class:done={softPhase > i}>{label}</div>
					{#if i < 2}<span class="soft-arrow">→</span>{/if}
				{/each}
			</div>
			<div class="soft-rows">
				{#each softItems as item (item.token)}
					<div class="soft-row">
						<span class="soft-token">{item.token}</span>
						<div class="soft-track">
							<span class="soft-fill {item.kind}" style={`width:${item.width}%`}></span>
						</div>
						<span class="soft-value">{item.display}</span>
					</div>
				{/each}
			</div>
			<div class="soft-footer">
				<span class="soft-sum">{softFooter}</span>
				<span class="soft-hint">
					{softPhase === 0
						? '先取指数：把所有分数变成非负数'
						: softPhase === 1
							? '指数放大了分数之间的差距'
							: '再除以总和：每一行都变成概率分布'}
				</span>
			</div>
			<p class="anim-caption">
				看第 {ROW_IDX + 1} 个词元「{tokens[ROW_IDX]}」这一行：−∞ 的位置指数为 0，其余分数取指数后归一化，所有概率加起来正好等于 1。
			</p>
		</div>
	{:else if stage === 4}
		<div class="anim-body ws-anim">
			<div class="ws-grid">
				<div class="ws-branches">
					{#each tokens as tok, k}
						<div
							class="ws-branch"
							class:active={k === wsStep && !wsComplete}
							class:done={k < wsStep || wsComplete}
						>
							<span class="ws-weight">{wsWeights[k].toFixed(2)}</span>
							<span class="ws-x">×</span>
							<div class="vec-node v small">
								<span>V({tok})</span>
								<code>{vecText(current.v[k])}</code>
							</div>
							<span class="flow-track ws-track">
								<span class="flow-dot"></span>
							</span>
						</div>
					{/each}
				</div>
				<div class="ws-output" class:complete={wsComplete}>
					<span class="ws-out-label">
						{wsComplete ? `最终 O「${tokens[ROW_IDX]}」` : `累计 ${wsStep + 1} / ${tokens.length}`}
					</span>
					<div class="ws-vector">{vecText(wsPartial)}</div>
					<small>
						{wsComplete
							? `= 第 ${ROW_IDX + 1} 行 A × V`
							: `+ ${wsWeights[wsStep].toFixed(2)} × V(${tokens[wsStep]})`}
					</small>
				</div>
			</div>
			<div class="ws-formula">
				{#each tokens as tok, k}
					<span
						class="ws-term"
						class:term-active={k === wsStep && !wsComplete}
						class:term-done={k < wsStep || wsComplete}
					>
						{wsWeights[k].toFixed(2)}×V({tok})
					</span>
					{#if k < tokens.length - 1}<span class="ws-plus">+</span>{/if}
				{/each}
				<span class="ws-eq">=</span>
				<strong>{vecText(wsPartial)}</strong>
			</div>
			<p class="anim-caption">
				注意力权重决定「读取多少」，Value 决定「读取什么」；把三个 Value 逐项按权重乘开后相加，就得到当前词元融合前文后的输出向量。
			</p>
		</div>
	{:else if stage === 5}
		<div class="anim-body concat-anim">
			<div class="concat-heads">
				{#each allHeads as h, hi}
					<div
						class="concat-head"
						class:active={hi === concatBuilt - 1 && !concatComplete}
						class:done={hi < concatBuilt}
						style={`--hc:${HEAD_COLORS[hi]}`}
					>
						<div class="concat-head-title">Head {hi + 1}</div>
						<div class="concat-cells">
							{#each h.out[ROW_IDX] as val}
								<span class="concat-cell">{fmt(val)}</span>
							{/each}
						</div>
						<span class="concat-head-sub">取「{tokens[ROW_IDX]}」行</span>
					</div>
				{/each}
			</div>
			<div class="concat-merge">
				<span class="concat-arrow">↓ 横向拼接 ↓</span>
			</div>
			<div class="concat-output-row">
				<span class="concat-output-label">Concat「{tokens[ROW_IDX]}」· 6 维</span>
				<div class="concat-cells big">
					{#each concatRow as val, i}
						{@const headOfCell = Math.floor(i / 2)}
						<span
							class="concat-cell"
							class:shown={headOfCell < concatBuilt}
							style={`--hc:${HEAD_COLORS[headOfCell]}`}
						>
							{fmt(val)}
						</span>
					{/each}
				</div>
				<small class="concat-note">
					{concatComplete
						? '拼接后再乘输出投影 W^O，融合各头信息。'
						: `正在拼接 Head ${concatBuilt} / ${allHeads.length}`}
				</small>
			</div>
			<p class="anim-caption">
				每个头各自输出 2 维，3 个头依次横向拼接成 6 维；不同头关注不同关系，拼接后同时保留多种观察视角。
			</p>
		</div>
	{/if}
</div>

<style lang="scss">
	.anim-panel {
		margin: 0.45rem 0 0.65rem;
		padding: 0.55rem 0.65rem 0.6rem;
		border: 1px dashed rgba(59, 130, 246, 0.3);
		border-radius: 0.55rem;
		background: linear-gradient(135deg, rgba(239, 246, 255, 0.85), rgba(255, 255, 255, 0.92));
	}

	.anim-head {
		display: flex;
		align-items: center;
		gap: 0.5rem;
		margin-bottom: 0.45rem;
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
		padding: 0.1rem 0.4rem;
		border: 1px solid rgba(59, 130, 246, 0.28);
		border-radius: 999px;
		background: rgba(255, 255, 255, 0.8);
		color: theme('colors.blue.600');
		font-size: 0.65rem;
		cursor: pointer;
		transition: background 0.15s, border-color 0.15s;

		&:hover {
			background: rgba(59, 130, 246, 0.1);
			border-color: rgba(59, 130, 246, 0.5);
		}
	}

	.anim-body {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
	}

	.anim-caption {
		margin: 0;
		font-size: 0.7rem;
		line-height: 1.5;
		color: theme('colors.gray.600');

		code {
			padding: 0.05rem 0.25rem;
			border-radius: 0.25rem;
			background: rgba(59, 130, 246, 0.1);
			color: theme('colors.blue.700');
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.66rem;
		}
	}

	.anim-mini-label {
		font-size: 0.62rem;
		color: theme('colors.gray.500');
	}

	@keyframes livePulse {
		0%,
		100% {
			box-shadow: 0 0 0 0 rgba(59, 130, 246, 0.4);
			opacity: 1;
		}
		50% {
			box-shadow: 0 0 0 5px rgba(59, 130, 246, 0);
			opacity: 0.55;
		}
	}

	@keyframes flowDot {
		0% {
			left: 0;
			opacity: 0;
			transform: scale(0.7);
		}
		15% {
			opacity: 1;
			transform: scale(1);
		}
		85% {
			opacity: 1;
		}
		100% {
			left: 100%;
			opacity: 0;
			transform: scale(0.85);
		}
	}

	.flow-track {
		position: relative;
		display: block;
		flex: 1;
		min-width: 34px;
		height: 2px;
		border-radius: 999px;
		background: linear-gradient(90deg, rgba(148, 163, 184, 0.35), currentColor);
		color: #94a3b8;

		&.wide {
			min-width: 80px;
		}
	}

	.flow-dot {
		position: absolute;
		top: 50%;
		left: 0;
		width: 8px;
		height: 8px;
		margin-top: -4px;
		border-radius: 999px;
		background: currentColor;
		box-shadow: 0 0 0 4px color-mix(in srgb, currentColor 18%, transparent);
		animation: flowDot 1.35s ease-in-out infinite;
	}

	.vec-node {
		display: inline-flex;
		flex-direction: column;
		gap: 0.1rem;
		padding: 0.32rem 0.45rem;
		border: 1px solid rgba(148, 163, 184, 0.28);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.94);
		font-size: 0.66rem;
		line-height: 1.25;
		white-space: nowrap;

		span {
			font-size: 0.62rem;
			font-weight: 600;
			color: theme('colors.gray.500');
		}
		code {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.68rem;
			color: theme('colors.gray.800');
		}

		&.q {
			border-color: rgba(59, 130, 246, 0.35);
			span {
				color: theme('colors.blue.600');
			}
		}
		&.k {
			border-color: rgba(239, 68, 68, 0.3);
			span {
				color: theme('colors.red.600');
			}
		}
		&.v {
			border-color: rgba(16, 185, 129, 0.35);
			span {
				color: theme('colors.emerald.600');
			}
		}
		&.small {
			padding: 0.22rem 0.38rem;
			font-size: 0.62rem;
			code {
				font-size: 0.63rem;
			}
		}
	}

	/* Stage 0 */
	.qkv-flow {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.55rem;
	}
	.qkv-input {
		display: inline-flex;
		flex-direction: column;
		gap: 0.1rem;
		min-width: 6.8rem;
		padding: 0.35rem 0.5rem;
		border: 1px solid rgba(59, 130, 246, 0.32);
		border-radius: 0.45rem;
		background: rgba(239, 246, 255, 0.9);
		animation: activePulse 1.5s ease-in-out infinite;

		strong {
			font-size: 0.8rem;
			color: theme('colors.blue.800');
		}
		code {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.68rem;
			color: theme('colors.gray.700');
		}
	}
	.qkv-lanes {
		display: flex;
		flex: 1;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.45rem;
	}
	.qkv-lane {
		display: flex;
		flex: 1;
		min-width: 9.5rem;
		align-items: center;
		gap: 0.35rem;
		color: #2563eb;

		&.k {
			color: #dc2626;
		}
		&.v {
			color: #059669;
		}
	}
	.qkv-op {
		font-size: 0.66rem;
		font-weight: 700;
		white-space: nowrap;
	}

	@keyframes activePulse {
		0%,
		100% {
			box-shadow: 0 0 0 0 rgba(59, 130, 246, 0.18);
		}
		50% {
			box-shadow: 0 0 0 5px rgba(59, 130, 246, 0);
		}
	}

	/* Stage 1 */
	.dot-flow {
		display: flex;
		align-items: center;
		gap: 0.5rem;
		flex-wrap: wrap;
	}
	.dot-center {
		display: flex;
		flex: 1;
		min-width: 12rem;
		flex-direction: column;
		align-items: center;
		gap: 0.32rem;
	}
	.pair-products {
		display: flex;
		align-items: center;
		gap: 0.25rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.68rem;
	}
	.mul-pair {
		display: inline-flex;
		align-items: center;
		gap: 0.2rem;
		padding: 0.14rem 0.32rem;
		border-radius: 999px;
		background: rgba(255, 255, 255, 0.85);
		border: 1px solid rgba(148, 163, 184, 0.3);
	}
	.q-val {
		color: theme('colors.blue.600');
		font-weight: 700;
	}
	.k-val {
		color: theme('colors.red.600');
		font-weight: 700;
	}
	.mul-sign,
	.plus-sign {
		color: theme('colors.gray.400');
	}
	.calc-pill {
		padding: 0.18rem 0.55rem;
		border-radius: 999px;
		background: rgba(99, 102, 241, 0.1);
		color: theme('colors.indigo.700');
		font-size: 0.68rem;
		white-space: nowrap;

		strong {
			color: theme('colors.indigo.800');
		}
	}
	.score-bars {
		display: flex;
		flex-direction: column;
		gap: 0.22rem;
		padding: 0.3rem 0.4rem;
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.65);
	}
	.score-bar-row {
		display: grid;
		grid-template-columns: 2.2rem minmax(4rem, 1fr) 2.6rem;
		align-items: center;
		gap: 0.35rem;
		font-size: 0.64rem;
		color: theme('colors.gray.600');

		strong {
			text-align: right;
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			color: theme('colors.gray.700');
		}
		&.active {
			.score-token {
				color: theme('colors.blue.700');
				font-weight: 700;
			}
			strong {
				color: theme('colors.blue.700');
			}
		}
	}
	.score-token {
		white-space: nowrap;
	}
	.score-track {
		height: 0.42rem;
		overflow: hidden;
		border-radius: 999px;
		background: rgba(148, 163, 184, 0.16);
	}
	.score-fill {
		display: block;
		height: 100%;
		border-radius: 999px;
		background: linear-gradient(90deg, #60a5fa, #2563eb);
		transition: width 0.7s ease;

		&.neg {
			background: linear-gradient(90deg, #fca5a5, #ef4444);
		}
	}
	.score-bar-row.active .score-fill {
		box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.16);
	}

	/* Stage 2 */
	.mask-anim {
		display: flex;
		flex-direction: row;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.65rem;
	}
	.mask-grid-wrap {
		flex: 0 0 auto;
	}
	.mask-grid {
		display: grid;
		grid-template-columns: auto repeat(3, minmax(3.1rem, 1fr));
		gap: 2px;
		padding: 0.3rem;
		border: 1px solid rgba(99, 102, 241, 0.18);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.72);
		font-size: 0.64rem;
	}
	.mask-corner,
	.mask-colhead,
	.mask-rowhead {
		display: flex;
		align-items: center;
		justify-content: center;
		min-height: 1.5rem;
		padding: 0.12rem 0.25rem;
		color: theme('colors.gray.500');
		font-size: 0.62rem;
		white-space: nowrap;
	}
	.mask-rowhead {
		justify-content: flex-end;
	}
	.mask-cell {
		display: flex;
		align-items: center;
		justify-content: center;
		min-height: 1.5rem;
		padding: 0.12rem 0.25rem;
		border-radius: 0.22rem;
		background: rgba(99, 102, 241, 0.08);
		color: theme('colors.gray.700');
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-variant-numeric: tabular-nums;
		transition: background 0.25s, color 0.25s, transform 0.25s;

		&.blocked {
			background: rgba(148, 163, 184, 0.14);
			color: theme('colors.gray.400');
			font-family: inherit;
		}
		&.active-row {
			transform: scale(1.06);
			background: rgba(59, 130, 246, 0.2);
			color: theme('colors.blue.800');
			font-weight: 700;
			box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.22);
		}
		&.active-row.blocked,
		&.focus-blocked {
			background: rgba(239, 68, 68, 0.12);
			color: theme('colors.red.500');
			box-shadow: 0 0 0 2px rgba(239, 68, 68, 0.18);
			animation: blockedFlash 0.8s ease-in-out infinite alternate;
		}
	}
	.mask-side {
		display: flex;
		flex: 1;
		min-width: 12rem;
		flex-direction: column;
		gap: 0.35rem;
	}
	.mask-row-label {
		font-size: 0.7rem;
		color: theme('colors.gray.600');

		strong {
			color: theme('colors.blue.700');
		}
	}
	.mask-tokens {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
	}
	.mask-token {
		display: inline-flex;
		flex-direction: column;
		align-items: center;
		gap: 0.08rem;
		padding: 0.26rem 0.42rem;
		border: 1px solid rgba(148, 163, 184, 0.25);
		border-radius: 0.38rem;
		background: rgba(255, 255, 255, 0.7);
		font-size: 0.68rem;
		color: theme('colors.gray.500');
		transition: all 0.3s;

		span {
			font-weight: 600;
		}
		small {
			font-size: 0.56rem;
			white-space: nowrap;
		}
		&.visible {
			border-color: rgba(16, 185, 129, 0.3);
			background: rgba(240, 253, 244, 0.85);
			color: theme('colors.emerald.700');
		}
		&.blocked {
			opacity: 0.55;
			border-color: rgba(239, 68, 68, 0.22);
			background: rgba(254, 242, 242, 0.7);
			color: theme('colors.red.500');
		}
		&.query {
			border-color: rgba(59, 130, 246, 0.45);
			color: theme('colors.blue.700');
			animation: activePulse 1.5s ease-in-out infinite;
		}
	}
	.mask-msg {
		margin: 0;
		font-size: 0.68rem;
		line-height: 1.45;
		color: theme('colors.gray.600');
	}

	@keyframes blockedFlash {
		from {
			background: rgba(239, 68, 68, 0.1);
		}
		to {
			background: rgba(239, 68, 68, 0.2);
		}
	}

	/* Stage 3 */
	.soft-phase-row {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0.35rem;
		flex-wrap: wrap;
	}
	.soft-phase {
		padding: 0.16rem 0.5rem;
		border-radius: 999px;
		border: 1px solid rgba(148, 163, 184, 0.28);
		background: rgba(255, 255, 255, 0.72);
		color: theme('colors.gray.500');
		font-size: 0.64rem;
		font-weight: 600;
		transition: all 0.3s;

		&.done {
			border-color: rgba(124, 58, 237, 0.25);
			background: rgba(245, 243, 255, 0.85);
			color: theme('colors.violet.600');
		}
		&.active {
			border-color: rgba(124, 58, 237, 0.45);
			background: rgba(237, 233, 254, 0.95);
			color: theme('colors.violet.700');
			box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.1);
		}
	}
	.soft-arrow {
		color: theme('colors.gray.400');
		font-size: 0.7rem;
	}
	.soft-rows {
		display: flex;
		flex-direction: column;
		gap: 0.24rem;
		padding: 0.3rem 0.45rem;
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.68);
	}
	.soft-row {
		display: grid;
		grid-template-columns: 2.4rem minmax(4rem, 1fr) 3.2rem;
		align-items: center;
		gap: 0.4rem;
		font-size: 0.68rem;
		color: theme('colors.gray.700');
	}
	.soft-token {
		font-weight: 600;
	}
	.soft-track {
		height: 0.55rem;
		overflow: hidden;
		border-radius: 999px;
		background: rgba(148, 163, 184, 0.16);
	}
	.soft-fill {
		display: block;
		height: 100%;
		border-radius: 999px;
		transition: width 0.75s cubic-bezier(0.22, 1, 0.36, 1);

		&.raw {
			background: linear-gradient(90deg, #818cf8, #6366f1);
		}
		&.raw.neg {
			background: linear-gradient(90deg, #fca5a5, #f87171);
		}
		&.blocked {
			background: transparent;
		}
		&.exp {
			background: linear-gradient(90deg, #fcd34d, #f59e0b);
		}
		&.prob {
			background: linear-gradient(90deg, #c4b5fd, #7c3aed);
		}
	}
	.soft-value {
		text-align: right;
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
		color: theme('colors.gray.700');
	}
	.soft-footer {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 0.25rem;
		font-size: 0.65rem;
	}
	.soft-sum {
		font-weight: 700;
		color: theme('colors.violet.700');
	}
	.soft-hint {
		color: theme('colors.gray.500');
	}

	/* Stage 4 */
	.ws-grid {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.55rem;
	}
	.ws-branches {
		display: flex;
		flex: 1;
		min-width: 17rem;
		flex-direction: column;
		gap: 0.22rem;
	}
	.ws-branch {
		display: flex;
		align-items: center;
		gap: 0.32rem;
		color: #94a3b8;
		opacity: 0.55;
		transition: opacity 0.3s, color 0.3s;

		&.active {
			opacity: 1;
			color: #7c3aed;

			.vec-node {
				border-color: rgba(124, 58, 237, 0.45);
				box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.1);
			}
		}
		&.done {
			opacity: 0.9;
			color: #10b981;
		}
	}
	.ws-weight {
		min-width: 2.1rem;
		text-align: right;
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.7rem;
		font-weight: 700;
		color: theme('colors.violet.700');
	}
	.ws-x,
	.ws-plus,
	.ws-eq {
		color: theme('colors.gray.400');
		font-size: 0.68rem;
	}
	.ws-track {
		min-width: 28px;
	}
	.ws-output {
		display: inline-flex;
		flex-direction: column;
		align-items: center;
		gap: 0.16rem;
		min-width: 8.2rem;
		padding: 0.42rem 0.55rem;
		border: 1px solid rgba(245, 158, 11, 0.42);
		border-radius: 0.48rem;
		background: rgba(255, 251, 235, 0.92);
		transition: box-shadow 0.3s, transform 0.3s;

		&.complete {
			box-shadow: 0 0 0 4px rgba(245, 158, 11, 0.12);
			transform: scale(1.03);
		}
	}
	.ws-out-label {
		font-size: 0.62rem;
		font-weight: 600;
		color: theme('colors.amber.700');
		white-space: nowrap;
	}
	.ws-vector {
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.74rem;
		font-weight: 700;
		color: theme('colors.gray.800');
		white-space: nowrap;
	}
	.ws-output small {
		font-size: 0.58rem;
		color: theme('colors.gray.500');
		white-space: nowrap;
	}
	.ws-formula {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.25rem;
		padding: 0.25rem 0.4rem;
		border-radius: 0.35rem;
		background: rgba(255, 255, 255, 0.65);
		font-size: 0.62rem;
		color: theme('colors.gray.600');

		strong {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			color: theme('colors.gray.800');
		}
	}
	.ws-term {
		padding: 0.05rem 0.22rem;
		border-radius: 999px;
		transition: all 0.3s;

		&.term-active {
			background: rgba(124, 58, 237, 0.12);
			color: theme('colors.violet.700');
			font-weight: 700;
		}
		&.term-done {
			color: theme('colors.emerald.700');
		}
	}

	/* Stage 5 */
	.concat-heads {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		gap: 0.4rem;
	}
	.concat-head {
		--hc: #3b82f6;
		display: flex;
		flex: 1;
		min-width: 7.5rem;
		flex-direction: column;
		align-items: center;
		gap: 0.22rem;
		padding: 0.34rem 0.4rem;
		border: 1px solid color-mix(in srgb, var(--hc) 32%, transparent);
		border-radius: 0.42rem;
		background: color-mix(in srgb, var(--hc) 7%, white);
		opacity: 0.42;
		transition: all 0.35s ease;

		&.done {
			opacity: 0.85;
		}
		&.active {
			opacity: 1;
			transform: translateY(-2px);
			box-shadow: 0 0 0 3px color-mix(in srgb, var(--hc) 16%, transparent);
		}
	}
	.concat-head-title {
		font-size: 0.64rem;
		font-weight: 700;
		color: var(--hc);
	}
	.concat-head-sub {
		font-size: 0.56rem;
		color: theme('colors.gray.500');
		white-space: nowrap;
	}
	.concat-cells {
		display: flex;
		gap: 2px;
	}
	.concat-cell {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		min-width: 2.5rem;
		padding: 0.16rem 0.22rem;
		border: 1px solid color-mix(in srgb, var(--hc) 28%, transparent);
		border-radius: 0.22rem;
		background: rgba(255, 255, 255, 0.8);
		color: theme('colors.gray.700');
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.68rem;
		font-weight: 600;
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
	}
	.concat-merge {
		display: flex;
		align-items: center;
		justify-content: center;
		min-height: 1.1rem;
	}
	.concat-arrow {
		font-size: 0.64rem;
		font-weight: 600;
		color: theme('colors.amber.700');
		animation: arrowBob 1.1s ease-in-out infinite;
	}
	.concat-output-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: center;
		gap: 0.4rem;
		padding: 0.35rem 0.45rem;
		border: 1px solid rgba(245, 158, 11, 0.35);
		border-radius: 0.42rem;
		background: rgba(255, 251, 235, 0.82);
	}
	.concat-output-label {
		font-size: 0.64rem;
		font-weight: 700;
		color: theme('colors.amber.700');
		white-space: nowrap;
	}
	.concat-cells.big .concat-cell {
		min-width: 2.75rem;
		padding: 0.2rem 0.26rem;
		opacity: 0.16;
		transform: translateY(-6px) scale(0.94);
		transition: opacity 0.35s ease, transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);

		&.shown {
			opacity: 1;
			transform: translateY(0) scale(1);
			background: color-mix(in srgb, var(--hc) 9%, white);
		}
	}
	.concat-note {
		font-size: 0.6rem;
		color: theme('colors.gray.500');
	}

	@keyframes arrowBob {
		0%,
		100% {
			transform: translateY(0);
		}
		50% {
			transform: translateY(3px);
		}
	}

	@media (max-width: 720px) {
		.anim-panel {
			padding: 0.5rem;
		}
		.mask-grid {
			grid-template-columns: auto repeat(3, minmax(2.6rem, 1fr));
		}
		.concat-head {
			min-width: 6.4rem;
		}
	}
</style>
