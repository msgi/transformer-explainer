<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import Katex from '~/utils/Katex.svelte';

	const TOKENS = [
		{ text: '今天', id: 10430, vec: [0.8, -0.2, 0.4, 0.1] },
		{ text: '天气', id: 4217, vec: [0.1, 0.9, -0.3, 0.4] },
		{ text: '很好', id: 7120, vec: [0.6, 0.2, 0.7, -0.1] },
		{ text: '，', id: 3837, vec: [0.1, 0.1, 0.1, 0.1] },
		{ text: '我们', id: 11027, vec: [0.5, -0.6, 0.2, 0.3] },
		{ text: '一起', id: 16221, vec: [0.2, 0.5, 0.4, -0.5] },
		{ text: '去', id: 896, vec: [0.4, -0.1, 0.8, 0.5] }
	];

	const STAGES = [
		{
			label: '分词与编号',
			formula: '"\\text{今天天气很好，我们一起去}" \\;\\rightarrow\\; [t_1, \\ldots, t_7] \\;\\rightarrow\\; [\\mathrm{ID}_1, \\ldots, \\mathrm{ID}_7]'
		},
		{
			label: '词向量查表',
			formula: 'e_t = E[\\mathrm{ID}_t] \\in \\mathbb{R}^{d}, \\qquad E \\in \\mathbb{R}^{151936 \\times 896}'
		},
		{
			label: 'RoPE 旋转',
			formula: '\\tilde{q}_m = R(m\\theta)\\,q, \\quad \\tilde{k}_n = R(n\\theta)\\,k, \\quad \\tilde{q}_m^\\top \\tilde{k}_n = \\lVert q\\rVert\\lVert k\\rVert\\cos((m-n)\\theta)'
		}
	];

	let stage = 0;
	let frame = 0;
	let timer: ReturnType<typeof setInterval> | undefined;

	onMount(() => {
		timer = setInterval(() => {
			frame += 1;
		}, 1300);
	});

	onDestroy(() => {
		if (timer) clearInterval(timer);
	});

	let prevStage = -1;
	let scanIdx = 0;
	let scanDone = false;
	let activeRow = 0;
	$: if (stage !== prevStage) {
		prevStage = stage;
		frame = 0;
	}

	$: scanIdx = Math.min(frame % (TOKENS.length + 1), TOKENS.length - 1);
	$: scanDone = frame % (TOKENS.length + 1) >= TOKENS.length;
	$: activeRow = frame % TOKENS.length;

	// Stage 2: RoPE 2D toy demo
	let posM = 2;
	let posN = 4;
	let angleM = 0;
	let angleN = 0;
	let qEnd = { x: 0, y: 0 };
	let kEnd = { x: 0, y: 0 };
	let dot = 1;
	let relLabel = '0（同一位置）';
	const CX = 150;
	const CY = 126;
	const RADIUS = 88;
	const BASE_THETA = 0.55;
	const endPoint = (angle: number) => ({
		x: CX + RADIUS * Math.cos(angle),
		y: CY - RADIUS * Math.sin(angle)
	});
	$: angleM = posM * BASE_THETA;
	$: angleN = posN * BASE_THETA;
	$: qEnd = endPoint(angleM);
	$: kEnd = endPoint(angleN);
	$: dot = Math.cos(angleM - angleN);
	$: relLabel = posM === posN ? '0（同一位置）' : `${Math.abs(posM - posN)} 个词元`;
	const fmt = (v: number, digits = 3) => `${v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)}`;
	const fmt2 = (v: number) => {
		const rounded = Math.abs(v) < 0.005 ? 0 : v;
		return `${rounded < 0 ? '−' : ''}${Math.abs(rounded).toFixed(2)}`;
	};
	const cellTone = (v: number) => (v >= 0 ? 'pos' : 'neg');
	const presets = [
		{ label: '同位置', m: 2, n: 2 },
		{ label: '相邻', m: 2, n: 3 },
		{ label: '相距 2', m: 2, n: 4 },
		{ label: '相距 4', m: 1, n: 5 }
	];
	const applyPreset = (m: number, n: number) => {
		posM = m;
		posN = n;
	};
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互实验 · 文本进入模型之前</div>
			<h4>从一句话到向量：分词、查表与 RoPE</h4>
		</div>
		<div class="dims-badge">示例：7 个词元 × 4 维（实际 896 维）</div>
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
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">分词器从左到右把文本切成词元，并映射为词元 ID</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="token-line">
					{#each TOKENS as tok, i}
						<div
							class="token-chip"
							class:active={!scanDone && i === scanIdx}
							class:done={scanDone || i < scanIdx}
						>
							<span class="token-text">{tok.text}</span>
							<span class="token-id">ID {tok.id}</span>
						</div>
					{/each}
				</div>
				<div class="scan-note">
					{#if scanDone}
						分词完成：7 个词元对应 7 个整数 ID。模型看到的不是汉字，而是一串 ID。
					{:else}
						正在切分词元 {scanIdx + 1} / {TOKENS.length}：「{TOKENS[scanIdx].text}」→ ID {TOKENS[scanIdx].id}
					{/if}
				</div>
				<p class="anim-caption">
					真实模型使用 BPE / 子词分词：常见词可能是一个词元，生僻词会被拆成多个片段。Qwen2.5 的完整词表包含 151,936
					个词元；每个词元都有唯一 ID，但 ID 只是编号，不携带语义大小关系。
				</p>
			</div>
		{:else if stage === 1}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">用词元 ID 去嵌入矩阵 E 中取出对应的一行</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="emb-table-wrap">
					<table class="emb-table">
						<thead>
							<tr>
								<th>词元</th>
								<th>ID</th>
								<th>d1</th>
								<th>d2</th>
								<th>d3</th>
								<th>d4</th>
								<th>备注</th>
							</tr>
						</thead>
						<tbody>
							{#each TOKENS as tok, i}
								<tr class:active={i === activeRow} class:done={i < activeRow}>
									<td class="tok-cell">{tok.text}</td>
									<td class="id-cell">{tok.id}</td>
									{#each tok.vec as v}
										<td><span class="num-cell {cellTone(v)}">{fmt2(v)}</span></td>
									{/each}
									<td class="note-cell">{i === activeRow ? `E[${tok.id}] → 取出 4 维示例向量` : '—'}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
				<div class="insight">
					<strong>查表不是计算：</strong>
					嵌入矩阵 E 的第 ID 行就是该词元的向量，所以“今天”每次出现都会得到同一个基础向量。训练后，语义或用法相近的词元向量方向会更接近。
					Qwen2.5-0.5B 中每个词元是 896 维，整张表为 151,936 × 896（约 1.36 亿参数）。
				</div>
				<p class="anim-caption">
					这里缩成 4 维只是为了看清“按 ID 取一行”：实际向量会有几百到几千个分量，每个分量都可以理解为某种语义特征强弱的连续数值。
				</p>
			</div>
		{:else}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>交互演示</span>
					<span class="anim-subtitle">RoPE 用位置 m 和 n 旋转 Q、K，点积只依赖相对距离</span>
					<button class="anim-replay" on:click={() => applyPreset(2, 4)}>重置</button>
				</div>
				<div class="rope-layout">
					<div class="rope-canvas">
						<svg viewBox="0 0 300 252" role="img" aria-label="RoPE 二维旋转示意图">
							<defs>
								<marker id="rope-arrow-q" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
									<path d="M 0 0 L 10 5 L 0 10 z" fill="#7c3aed" />
								</marker>
								<marker id="rope-arrow-k" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
									<path d="M 0 0 L 10 5 L 0 10 z" fill="#2563eb" />
								</marker>
							</defs>
							<circle cx={CX} cy={CY} r={RADIUS} fill="none" stroke="rgba(148,163,184,0.25)" stroke-dasharray="4 4" />
							<line x1={CX - 112} y1={CY} x2={CX + 118} y2={CY} stroke="rgba(148,163,184,0.45)" />
							<line x1={CX} y1={CY + 112} x2={CX} y2={CY - 116} stroke="rgba(148,163,184,0.45)" />
							<text x={CX + 118} y={CY + 14} font-size="9" fill="#94a3b8">实轴</text>
							<line
								x1={CX}
								y1={CY}
								x2={kEnd.x}
								y2={kEnd.y}
								stroke="#2563eb"
								stroke-width="2.6"
								marker-end="url(#rope-arrow-k)"
							/>
							<line
								x1={CX}
								y1={CY}
								x2={qEnd.x}
								y2={qEnd.y}
								stroke="#7c3aed"
								stroke-width="2.6"
								marker-end="url(#rope-arrow-q)"
							/>
							<circle cx={CX} cy={CY} r="4.5" fill="#475569" />
							<text x={qEnd.x + 6} y={qEnd.y - 8} font-size="11" font-weight="700" fill="#6d28d9">
								Q(m={posM})
							</text>
							<text x={kEnd.x + 6} y={kEnd.y + 18} font-size="11" font-weight="700" fill="#1d4ed8">
								K(n={posN})
							</text>
							<text x={CX} y={242} text-anchor="middle" font-size="10" fill="#94a3b8">
								示意：设未旋转的 Q、K 都指向实轴正方向且长度为 1
							</text>
						</svg>
					</div>
					<div class="rope-side">
						<div class="rope-control">
							<label>
								<span>Query 位置 m</span>
								<strong>{posM}</strong>
								<input type="range" min="0" max="6" step="1" bind:value={posM} />
							</label>
							<label>
								<span>Key 位置 n</span>
								<strong>{posN}</strong>
								<input type="range" min="0" max="6" step="1" bind:value={posN} />
							</label>
						</div>
						<div class="preset-row">
							{#each presets as p}
								<button
									class="preset-btn"
									class:active={posM === p.m && posN === p.n}
									on:click={() => applyPreset(p.m, p.n)}
								>
									{p.label}
								</button>
							{/each}
						</div>
						<div class="rope-metrics">
							<div class="metric-pill">
								<span>旋转角 mθ</span>
								<strong>{fmt(angleM, 2)} rad</strong>
							</div>
							<div class="metric-pill">
								<span>旋转角 nθ</span>
								<strong>{fmt(angleN, 2)} rad</strong>
							</div>
							<div class="metric-pill highlight">
								<span>相对距离 |m − n|</span>
								<strong>{relLabel}</strong>
							</div>
							<div class="metric-pill score">
								<span>旋转后点积</span>
								<strong>{fmt(dot, 3)}</strong>
							</div>
						</div>
						<div class="calc-box">
							<code>q̃ₘ · k̃ₙ = cos(({posM} − {posN}) × {BASE_THETA}) = {fmt(dot, 3)}</code>
						</div>
					</div>
				</div>
				<div class="insight">
					<strong>为什么旋转能表示位置：</strong>
					位置每增加 1，就把二维向量旋转固定角度 θ。Q 转到 mθ、K 转到 nθ 后，两者的夹角正好是 (m−n)θ，所以点积只取决于相对距离，而不是绝对位置。Qwen2.5
					每个头的 64 维会被拆成 32 个二维平面，每个平面使用不同频率的 θ；RoPE 只旋转 Q 和 K，不旋转 V。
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
		<span class="ctrl-hint">点击步骤可切换；前两步会自动循环，RoPE 步骤可拖动位置滑块观察点积变化。</span>
	</div>
</div>

<style lang="scss">
	.lab-card {
		margin: 1rem 0 1.4rem;
		padding: 1rem 1.1rem 0.9rem;
		border: 1px solid rgba(124, 58, 237, 0.2);
		border-radius: 0.65rem;
		background: linear-gradient(180deg, rgba(245, 243, 255, 0.72), rgba(255, 255, 255, 0.96));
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
		color: theme('colors.violet.600');
		font-weight: 600;
	}
	.dims-badge {
		flex-shrink: 0;
		display: inline-flex;
		align-items: center;
		padding: 0.25rem 0.55rem;
		border-radius: 999px;
		background: rgba(124, 58, 237, 0.1);
		color: theme('colors.violet.700');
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
			border-color: theme('colors.violet.300');
			color: theme('colors.violet.600');
		}
		&.active {
			background: rgba(124, 58, 237, 0.1);
			border-color: rgba(124, 58, 237, 0.4);
			color: theme('colors.violet.700');
			.stage-num {
				background: theme('colors.violet.600');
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
			margin: 0.2rem 0;
		}
	}
	.anim-panel {
		margin: 0.45rem 0 0;
		padding: 0.55rem 0.65rem 0.6rem;
		border: 1px dashed rgba(124, 58, 237, 0.28);
		border-radius: 0.55rem;
		background: linear-gradient(135deg, rgba(245, 243, 255, 0.85), rgba(255, 255, 255, 0.92));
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
		color: theme('colors.violet.700');
	}
	.live-dot {
		width: 0.42rem;
		height: 0.42rem;
		border-radius: 999px;
		background: theme('colors.violet.500');
		animation: livePulse 1.5s ease-in-out infinite;
	}
	.anim-subtitle {
		color: theme('colors.gray.600');
		font-weight: 500;
	}
	.anim-replay {
		margin-left: auto;
		padding: 0.1rem 0.4rem;
		border: 1px solid rgba(124, 58, 237, 0.28);
		border-radius: 999px;
		background: rgba(255, 255, 255, 0.8);
		color: theme('colors.violet.600');
		font-size: 0.65rem;
		cursor: pointer;
		&:hover {
			background: rgba(124, 58, 237, 0.1);
		}
	}
	.token-line {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
		justify-content: center;
		padding: 0.35rem 0.2rem;
	}
	.token-chip {
		display: inline-flex;
		flex-direction: column;
		align-items: center;
		gap: 0.08rem;
		min-width: 3.7rem;
		padding: 0.3rem 0.4rem;
		border: 1px solid rgba(148, 163, 184, 0.28);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.85);
		opacity: 0.45;
		transition: all 0.25s ease;
		.token-text {
			font-size: 0.9rem;
			font-weight: 600;
			color: theme('colors.gray.700');
		}
		.token-id {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.6rem;
			color: theme('colors.gray.500');
		}
		&.done {
			opacity: 1;
			border-color: rgba(124, 58, 237, 0.28);
			background: rgba(245, 243, 255, 0.9);
			.token-text {
				color: theme('colors.violet.700');
			}
		}
		&.active {
			opacity: 1;
			transform: translateY(-3px) scale(1.04);
			border-color: rgba(124, 58, 237, 0.55);
			box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.14);
			background: #fff;
		}
	}
	.scan-note {
		margin-top: 0.15rem;
		text-align: center;
		font-size: 0.72rem;
		color: theme('colors.violet.700');
		font-weight: 500;
	}
	.anim-caption {
		margin: 0.45rem 0 0;
		font-size: 0.7rem;
		line-height: 1.5;
		color: theme('colors.gray.600');
	}
	.emb-table-wrap {
		overflow-x: auto;
	}
	.emb-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.68rem;
		th {
			padding: 0.26rem 0.3rem;
			font-size: 0.62rem;
			font-weight: 600;
			color: theme('colors.gray.500');
			text-align: center;
			border-bottom: 1px dashed theme('colors.gray.200');
		}
		td {
			padding: 0.22rem 0.25rem;
			text-align: center;
			color: theme('colors.gray.600');
			transition: background 0.25s;
		}
		tr {
			&.done {
				background: rgba(124, 58, 237, 0.03);
			}
			&.active {
				background: rgba(124, 58, 237, 0.09);
				box-shadow: inset 2px 0 0 #7c3aed;
			}
		}
		.tok-cell {
			font-weight: 600;
			color: theme('colors.gray.700');
			white-space: nowrap;
		}
		.id-cell {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			color: theme('colors.violet.700');
		}
		.note-cell {
			font-size: 0.6rem;
			color: theme('colors.gray.500');
			text-align: left;
			white-space: nowrap;
		}
	}
	.num-cell {
		display: inline-flex;
		justify-content: center;
		min-width: 2.15rem;
		padding: 0.1rem 0.16rem;
		border-radius: 0.24rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.64rem;
		font-weight: 600;
		&.pos {
			background: rgba(16, 185, 129, 0.1);
			color: theme('colors.emerald.700');
		}
		&.neg {
			background: rgba(239, 68, 68, 0.09);
			color: theme('colors.red.700');
		}
	}
	.insight {
		margin-top: 0.55rem;
		padding: 0.5rem 0.65rem;
		border-radius: 0.4rem;
		border-left: 3px solid theme('colors.violet.400');
		background: rgba(124, 58, 237, 0.055);
		font-size: 0.8rem;
		line-height: 1.65;
		color: theme('colors.gray.600');
		strong {
			color: theme('colors.violet.700');
		}
	}
	.rope-layout {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		gap: 0.6rem;
	}
	.rope-canvas {
		flex: 1;
		min-width: 17rem;
		display: flex;
		align-items: center;
		justify-content: center;
		border: 1px solid rgba(124, 58, 237, 0.16);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.75);
		svg {
			width: 100%;
			max-width: 300px;
			height: auto;
			display: block;
		}
	}
	.rope-side {
		flex: 1.25;
		min-width: 16rem;
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	.rope-control {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.45rem;
		label {
			display: flex;
			flex-direction: column;
			gap: 0.12rem;
			padding: 0.35rem 0.45rem;
			border: 1px solid theme('colors.gray.200');
			border-radius: 0.4rem;
			background: rgba(255, 255, 255, 0.8);
			font-size: 0.66rem;
			color: theme('colors.gray.500');
		}
		strong {
			font-size: 0.86rem;
			color: theme('colors.violet.700');
		}
		input[type='range'] {
			width: 100%;
			accent-color: #7c3aed;
			margin: 0.1rem 0 0;
		}
	}
	.preset-row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.28rem;
	}
	.preset-btn {
		padding: 0.16rem 0.45rem;
		border-radius: 999px;
		border: 1px solid theme('colors.gray.200');
		background: #fff;
		color: theme('colors.gray.600');
		font-size: 0.65rem;
		cursor: pointer;
		&:hover {
			border-color: theme('colors.violet.300');
			color: theme('colors.violet.600');
		}
		&.active {
			background: rgba(124, 58, 237, 0.1);
			border-color: rgba(124, 58, 237, 0.4);
			color: theme('colors.violet.700');
			font-weight: 600;
		}
	}
	.rope-metrics {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.35rem;
	}
	.metric-pill {
		display: flex;
		flex-direction: column;
		gap: 0.05rem;
		padding: 0.3rem 0.4rem;
		border-radius: 0.38rem;
		background: rgba(255, 255, 255, 0.82);
		border: 1px solid theme('colors.gray.200');
		span {
			font-size: 0.6rem;
			color: theme('colors.gray.500');
		}
		strong {
			font-size: 0.74rem;
			color: theme('colors.gray.700');
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		}
		&.highlight {
			border-color: rgba(124, 58, 237, 0.3);
			background: rgba(245, 243, 255, 0.85);
			strong {
				color: theme('colors.violet.700');
			}
		}
		&.score {
			border-color: rgba(37, 99, 235, 0.25);
			background: rgba(239, 246, 255, 0.8);
			strong {
				color: theme('colors.blue.700');
			}
		}
	}
	.calc-box {
		padding: 0.34rem 0.48rem;
		border: 1px solid rgba(148, 163, 184, 0.2);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.78);
		code {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.66rem;
			color: theme('colors.gray.700');
			white-space: normal;
			word-break: break-word;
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
			border-color: theme('colors.violet.400');
			color: theme('colors.violet.600');
		}
		&:disabled {
			opacity: 0.4;
			cursor: not-allowed;
		}
		&.primary {
			background: theme('colors.violet.600');
			border-color: theme('colors.violet.600');
			color: #fff;
			&:hover:not(:disabled) {
				background: theme('colors.violet.700');
				color: #fff;
			}
		}
	}
	.ctrl-hint {
		margin-left: auto;
		font-size: 0.7rem;
		color: theme('colors.gray.400');
	}
	@keyframes livePulse {
		0%,
		100% {
			box-shadow: 0 0 0 0 rgba(124, 58, 237, 0.4);
			opacity: 1;
		}
		50% {
			box-shadow: 0 0 0 5px rgba(124, 58, 237, 0);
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
		.rope-control,
		.rope-metrics {
			grid-template-columns: 1fr;
		}
	}
</style>
