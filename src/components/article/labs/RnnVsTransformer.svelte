<script lang="ts">
	import { onDestroy } from 'svelte';
	import Katex from '~/utils/Katex.svelte';

	const tokens = ['小', '狗', '和', '小', '猫', '玩'];
	const N = tokens.length;
	const VIEW_W = 660;
	const nodeW = 64;
	const nodeH = 36;
	const nodeY = 58;
	const nodeCy = nodeY + nodeH / 2;
	const cx = (i: number) => 46 + i * ((VIEW_W - 92) / (N - 1));

	let step = 1;
	let playing = false;
	let timer: ReturnType<typeof setInterval> | undefined;

	const stop = () => {
		playing = false;
		if (timer) {
			clearInterval(timer);
			timer = undefined;
		}
	};

	const togglePlay = () => {
		if (playing) {
			stop();
			return;
		}
		playing = true;
		if (step >= N) step = 1;
		timer = setInterval(() => {
			if (step >= N) {
				stop();
			} else {
				step += 1;
				if (step >= N) stop();
			}
		}, 760);
	};

	const reset = () => {
		stop();
		step = 1;
	};

	onDestroy(stop);

	$: queryIdx = step - 1;
	$: directArcs = Array.from({ length: queryIdx + 1 }, (_, j) => j);
	$: pathLength = step - 1;
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互演示 · 序列建模演进</div>
			<h4>RNN 串行递推 vs. Transformer 直接注意力</h4>
		</div>
		<div class="step-badge">t = {step} / {N} · 「{tokens[step - 1]}」</div>
	</div>

	<div class="lane">
		<div class="lane-title">
			<span class="dot rnn"></span>
			RNN：隐藏状态必须一步一步往后传
			<span class="lane-tag">串行 O(n)</span>
		</div>
		<svg viewBox={`0 0 ${VIEW_W} 112`} role="img" aria-label="RNN 按时间步串行传递隐藏状态">
			<defs>
				<marker id="rnn-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M 0 0 L 10 5 L 0 10 z" fill="#94a3b8" />
				</marker>
				<marker id="rnn-arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M 0 0 L 10 5 L 0 10 z" fill="#3b82f6" />
				</marker>
			</defs>
			{#each tokens as token, i}
				{#if i < N - 1}
					{@const active = i + 1 < step}
					<line
						x1={cx(i) + nodeW / 2}
						y1={nodeCy}
						x2={cx(i + 1) - nodeW / 2 - 4}
						y2={nodeCy}
						stroke={active ? '#3b82f6' : '#cbd5e1'}
						stroke-width={active ? 2.4 : 1.6}
						stroke-dasharray={active ? undefined : '4 4'}
						marker-end={active ? 'url(#rnn-arrow-active)' : 'url(#rnn-arrow)'}
					/>
				{/if}
			{/each}
			{#each tokens as token, i}
				{@const done = i < step}
				{@const current = i === queryIdx}
				<g opacity={done ? 1 : 0.35}>
					<rect
						x={cx(i) - nodeW / 2}
						y={nodeY}
						width={nodeW}
						height={nodeH}
						rx="9"
						fill={current ? '#dbeafe' : done ? '#eff6ff' : '#f8fafc'}
						stroke={current ? '#2563eb' : done ? '#93c5fd' : '#cbd5e1'}
						stroke-width={current ? 2 : 1.4}
					/>
					<text x={cx(i)} y={nodeCy + 5} text-anchor="middle" font-size="15" font-weight="600" fill={current ? '#1d4ed8' : '#334155'}>
						{token}
					</text>
					<text x={cx(i)} y={104} text-anchor="middle" font-size="11" fill={done ? '#64748b' : '#94a3b8'}>
						{done ? `h${i + 1}` : `h${i + 1} 待计算`}
					</text>
				</g>
			{/each}
		</svg>
	</div>

	<div class="lane">
		<div class="lane-title">
			<span class="dot attn"></span>
			Transformer：每个位置直接读取全部前文
			<span class="lane-tag">并行 O(1) 深度</span>
		</div>
		<svg viewBox={`0 0 ${VIEW_W} 126`} role="img" aria-label="Transformer 当前位置直接关注所有前文词元">
			<defs>
				<marker id="attn-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M 0 0 L 10 5 L 0 10 z" fill="#8b5cf6" />
				</marker>
			</defs>
			{#each directArcs as j}
				{#if j < queryIdx}
					{@const x1 = cx(j)}
					{@const x2 = cx(queryIdx)}
					{@const dist = queryIdx - j}
					<path
						d={`M ${x1} ${nodeY} Q ${(x1 + x2) / 2} ${nodeY - 20 - dist * 8} ${x2} ${nodeY}`}
						fill="none"
						stroke="#8b5cf6"
						stroke-width="1.8"
						opacity={0.85 - dist * 0.1}
						marker-end="url(#attn-arrow)"
					/>
				{/if}
			{/each}
			{#each tokens as token, i}
				{@const isQuery = i === queryIdx}
				{@const isTarget = i <= queryIdx}
				<g>
					<rect
						x={cx(i) - nodeW / 2}
						y={nodeY}
						width={nodeW}
						height={nodeH}
						rx="9"
						fill={isQuery ? '#ede9fe' : isTarget ? '#f5f3ff' : '#f8fafc'}
						stroke={isQuery ? '#7c3aed' : isTarget ? '#c4b5fd' : '#e2e8f0'}
						stroke-width={isQuery ? 2 : 1.4}
					/>
					<text
						x={cx(i)}
						y={nodeCy + 5}
						text-anchor="middle"
						font-size="15"
						font-weight="600"
						fill={isQuery ? '#6d28d9' : isTarget ? '#4c1d95' : '#94a3b8'}
					>
						{token}
					</text>
					{#if isQuery}
						<circle cx={cx(i)} cy={nodeY - 6} r="3.5" fill="#7c3aed" />
					{/if}
				</g>
			{/each}
		</svg>
	</div>

	<div class="metric-row">
		<div class="metric">
			<span class="metric-label">信息从第 1 个词传到当前位置</span>
			<strong>{pathLength} 次递推</strong>
			<small>RNN 串行依赖</small>
		</div>
		<div class="metric">
			<span class="metric-label">当前位置访问任意前文词元</span>
			<strong>{step === 1 ? '0 次' : '1 次'}注意力</strong>
			<small>Transformer 一步直达</small>
		</div>
		<div class="metric">
			<span class="metric-label">本步骤参与计算的词元</span>
			<strong>{tokens.slice(0, step).join('') || '—'}</strong>
			<small>长度 {step} / {N}</small>
		</div>
	</div>

	<div class="formula-strip">
		<div>
			<div class="formula-label">RNN 递推</div>
			<Katex
				style=""
				math={`h_t = \\tanh(W_x x_t + W_h h_{t-1} + b_h)`}
			/>
		</div>
		<div>
			<div class="formula-label">缩放点积注意力</div>
			<Katex
				style=""
				math={`\\mathrm{Attn}(Q,K,V)=\\mathrm{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V`}
			/>
		</div>
	</div>

	<div class="controls">
		<button class="ctrl-btn" on:click={reset} disabled={step === 1 && !playing}>重置</button>
		<button class="ctrl-btn" on:click={() => { stop(); step = Math.max(1, step - 1); }} disabled={step === 1}>上一步</button>
		<button class="ctrl-btn primary" on:click={() => { stop(); step = Math.min(N, step + 1); }} disabled={step === N}>下一步</button>
		<button class="ctrl-btn play" on:click={togglePlay}>{playing ? '暂停' : '自动播放'}</button>
		<span class="ctrl-hint">每步观察：当前词元需要经过几跳才能看到句首信息？</span>
	</div>
</div>

<style lang="scss">
	.lab-card {
		margin: 1rem 0 1.4rem;
		padding: 1rem 1.1rem 0.9rem;
		border: 1px solid rgba(124, 58, 237, 0.18);
		border-radius: 0.65rem;
		background: linear-gradient(180deg, rgba(250, 245, 255, 0.7), rgba(255, 255, 255, 0.95));
		box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
	}

	.lab-head {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 0.8rem;
		margin-bottom: 0.7rem;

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
		color: theme('colors.purple.600');
		font-weight: 600;
	}

	.step-badge {
		flex-shrink: 0;
		padding: 0.25rem 0.55rem;
		border-radius: 999px;
		background: rgba(124, 58, 237, 0.1);
		color: theme('colors.purple.700');
		font-size: 0.76rem;
		font-weight: 600;
		white-space: nowrap;
	}

	.lane {
		margin-top: 0.45rem;
		padding: 0.55rem 0.6rem 0.35rem;
		border-radius: 0.5rem;
		background: rgba(255, 255, 255, 0.85);
		border: 1px solid theme('colors.gray.200');

		svg {
			display: block;
			width: 100%;
			height: auto;
		}
	}

	.lane-title {
		display: flex;
		align-items: center;
		gap: 0.4rem;
		font-size: 0.82rem;
		font-weight: 600;
		color: theme('colors.gray.700');
		margin-bottom: 0.1rem;
	}

	.lane-tag {
		margin-left: auto;
		padding: 0.08rem 0.4rem;
		border-radius: 0.3rem;
		font-size: 0.68rem;
		font-weight: 500;
		background: theme('colors.gray.100');
		color: theme('colors.gray.500');
		white-space: nowrap;
	}

	.dot {
		width: 0.5rem;
		height: 0.5rem;
		border-radius: 50%;
		display: inline-block;
		flex-shrink: 0;

		&.rnn {
			background: theme('colors.blue.500');
		}
		&.attn {
			background: theme('colors.purple.500');
		}
	}

	.metric-row {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.5rem;
		margin-top: 0.6rem;
	}

	.metric {
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		padding: 0.5rem 0.6rem;
		border-radius: 0.45rem;
		background: rgba(255, 255, 255, 0.9);
		border: 1px solid theme('colors.gray.200');

		.metric-label {
			font-size: 0.68rem;
			line-height: 1.35;
			color: theme('colors.gray.500');
		}
		strong {
			font-size: 0.92rem;
			color: theme('colors.purple.700');
			font-weight: 600;
		}
		small {
			font-size: 0.68rem;
			color: theme('colors.gray.400');
		}
	}

	.formula-strip {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.5rem;
		margin-top: 0.6rem;

		> div {
			padding: 0.45rem 0.6rem;
			border-radius: 0.45rem;
			background: rgba(255, 255, 255, 0.78);
			border: 1px dashed theme('colors.gray.300');
			overflow-x: auto;
			min-height: 3.2rem;
		}
	}

	.formula-label {
		font-size: 0.68rem;
		color: theme('colors.gray.500');
		margin-bottom: 0.1rem;
	}

	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem;
		margin-top: 0.7rem;
	}

	.ctrl-btn {
		padding: 0.28rem 0.65rem;
		border-radius: 0.4rem;
		border: 1px solid theme('colors.gray.300');
		background: #fff;
		color: theme('colors.gray.600');
		font-size: 0.78rem;
		font-weight: 500;
		transition:
			background 0.15s,
			border-color 0.15s,
			color 0.15s;

		&:hover:not(:disabled) {
			border-color: theme('colors.blue.400');
			color: theme('colors.blue.600');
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
		&.play {
			border-color: theme('colors.purple.300');
			color: theme('colors.purple.700');
			background: rgba(124, 58, 237, 0.06);
		}
	}

	.ctrl-hint {
		margin-left: auto;
		font-size: 0.7rem;
		color: theme('colors.gray.400');
	}

	@media (max-width: 720px) {
		.lab-head {
			flex-direction: column;
		}
		.metric-row,
		.formula-strip {
			grid-template-columns: 1fr;
		}
		.ctrl-hint {
			margin-left: 0;
			width: 100%;
		}
	}
</style>
