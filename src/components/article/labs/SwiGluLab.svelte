<script lang="ts">
	import Katex from '~/utils/Katex.svelte';
	import MatrixTable from './MatrixTable.svelte';
	import SwiGluStageAnim from './SwiGluStageAnim.svelte';

	type Vec = number[];
	type Mat = number[][];

	const X: Vec = [0.8, -0.5, 1.0];
	const W_GATE: Mat = [
		[0.8, -0.3, 0.9, -0.6],
		[-0.4, 0.6, -0.5, 0.5],
		[0.8, -0.3, -0.2, -1.1]
	];
	const W_UP: Mat = [
		[0.9, 0.5, -0.6, 0.8],
		[-0.3, 0.8, 0.4, -0.2],
		[0.6, 0.7, 0.9, 0.5]
	];
	const W_DOWN: Mat = [
		[0.6, -0.3, 0.4],
		[-0.5, 0.8, 0.2],
		[0.3, 0.5, -0.6],
		[0.7, -0.2, 0.5]
	];

	const mmVec = (v: Vec, m: Mat): Vec =>
		m[0].map((_, j) => v.reduce((sum, vi, k) => sum + vi * m[k][j], 0));
	const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
	const silu = (z: number) => z * sigmoid(z);

	$: gatePre = mmVec(X, W_GATE);
	$: upPre = mmVec(X, W_UP);
	$: gateAct = gatePre.map(silu);
	$: hidden = gateAct.map((v, i) => v * upPre[i]);
	$: out = mmVec(hidden, W_DOWN);

	$: positiveDims = gateAct.flatMap((v, i) => (v > 0 ? [i + 1] : []));
	$: negativeDims = gateAct.flatMap((v, i) => (v < 0 ? [i + 1] : []));

	const STAGES = [
		{
			label: '双分支投影',
			formula: 'z_{\\mathrm{gate}} = x W_{\\mathrm{gate}}, \\qquad z_{\\mathrm{up}} = x W_{\\mathrm{up}}'
		},
		{
			label: 'SiLU 门控',
			formula: '\\mathrm{SiLU}(z) = z \\cdot \\sigma(z) = \\frac{z}{1 + e^{-z}}'
		},
		{
			label: '逐元素相乘',
			formula: 'h = \\mathrm{SiLU}(z_{\\mathrm{gate}}) \\odot z_{\\mathrm{up}}'
		},
		{
			label: '下投影输出',
			formula: 'y = h W_{\\mathrm{down}} = \\sum_{k=1}^{4} h_k\\, W_{\\mathrm{down}}[k,:]'
		},
		{
			label: '完整结构',
			formula:
				'\\mathrm{SwiGLU}(x) = \\left(\\mathrm{SiLU}(x W_{\\mathrm{gate}}) \\odot (x W_{\\mathrm{up}})\\right) W_{\\mathrm{down}}'
		}
	];

	let stage = 0;

	const fmt = (value: number, digits = 2) => {
		const rounded = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
		return `${rounded < 0 ? '−' : ''}${Math.abs(rounded).toFixed(digits)}`;
	};
	const vecText = (values: number[], digits = 2) => `[${values.map((v) => fmt(v, digits)).join(', ')}]`;
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互实验 · 门控前馈网络</div>
			<h4>SwiGLU：门控前馈网络的计算示例</h4>
		</div>
		<div class="dims-badge">
			<Katex math={'x \\in \\mathbb{R}^{3} \\;\\to\\; h \\in \\mathbb{R}^{4} \\;\\to\\; y \\in \\mathbb{R}^{3}'} />
		</div>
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
			<Katex displayMode style="" math={STAGES[stage].formula} />
		</div>

		<SwiGluStageAnim
			{stage}
			x={X}
			{gatePre}
			{upPre}
			{gateAct}
			{hidden}
			{out}
			wGate={W_GATE}
			wUp={W_UP}
			wDown={W_DOWN}
		/>

		{#if stage === 0}
			<div class="weight-row">
				<span class="mini-label">示例权重矩阵（Qwen2.5 实际为 896×4864）</span>
				<MatrixTable
					data={W_GATE}
					rowLabels={['x1', 'x2', 'x3']}
					colLabels={['k1', 'k2', 'k3', 'k4']}
					caption="W_gate (3×4)"
					tone="weight"
				/>
				<MatrixTable
					data={W_UP}
					rowLabels={['x1', 'x2', 'x3']}
					colLabels={['k1', 'k2', 'k3', 'k4']}
					caption="W_up (3×4)"
					tone="q"
				/>
			</div>
			<p class="stage-note">
				输入 x = {vecText(X)} 分别与 W_gate、W_up 相乘，得到两组 4 维预激活值。每个输出维度都是 x 的 3
				个分量与对应权重列的内积；Qwen2.5 的这两个投影都不带偏置。
			</p>
		{:else if stage === 1}
			<div class="insight">
				<strong>逐维激活：</strong>
				z_gate = {vecText(gatePre)} 经过 SiLU 后得到 g = {vecText(gateAct, 3)}。当 z 为正时，SiLU 近似保留该值；当 z
				为负时，输出被压到接近 0 但仍保留负号，而不是像 ReLU 那样直接截断为 0。
			</div>
			<p class="stage-note">
				SiLU（Sigmoid Linear Unit，也称 Swish）是平滑连续的门控函数：σ(z) 把任意实数映射到 (0,
				1)，再乘回 z 得到连续可微的非线性输出。它自身没有可学习参数，计算完全由 z 决定。
			</p>
		{:else if stage === 2}
			<div class="insight">
				<strong>逐元素相乘：</strong>门控 g 与内容 u 按相同维度逐项相乘，得到 h = g ⊙ u =
				{vecText(hidden)}。gate 决定每个通道通过多少，up 决定该通道携带什么内容。
			</div>
			<div class="sum-row">
				{#each hidden as _, i}
					<span class="sum-pill">
						k{i + 1}：{fmt(gateAct[i])} × {fmt(upPre[i])} = <strong>{fmt(hidden[i])}</strong>
					</span>
				{/each}
			</div>
			<p class="stage-note">
				正的门控会保留或放大对应内容，负的门控会削弱内容并反转符号。与传统 FFN 中固定的逐元素激活相比，SwiGLU
				多了一条可学习的门控分支，使每个隐藏维度都能根据当前输入动态调整强度。
			</p>
		{:else if stage === 3}
			<div class="matrix-row">
				<MatrixTable
					data={[hidden]}
					rowLabels={['h']}
					colLabels={['h1', 'h2', 'h3', 'h4']}
					caption="h (1×4)"
					tone="v"
				/>
				<MatrixTable
					data={W_DOWN}
					rowLabels={['h1', 'h2', 'h3', 'h4']}
					colLabels={['y1', 'y2', 'y3']}
					caption="W_down (4×3)"
					tone="concat"
				/>
				<span class="op-arrow">→</span>
				<MatrixTable
					data={[out]}
					rowLabels={['y']}
					colLabels={['y1', 'y2', 'y3']}
					caption="y = h W_down (1×3)"
					tone="concat"
				/>
			</div>
			<div class="insight">
				<strong>下投影展开：</strong>以第 1 个输出维度为例，y₁ =
				{hidden.map((hv, k) => `${fmt(hv)}×${fmt(W_DOWN[k][0])}`).join(' + ')} = {fmt(out[0])}。其余两个输出维度同样取
				h 与 W_down 对应列的加权和。
			</div>
			<p class="stage-note">
				W_down 的每一列对应一个输出维度，把 4 维隐藏表示重新混合回 3
				维模型表示。MLP 对每个词元独立执行同样的计算，输出随后与子层输入做残差相加。
			</p>
		{:else}
			<div class="sum-row">
				<span class="sum-pill">x：3 维</span>
				<span class="op-arrow">→</span>
				<span class="sum-pill">z_gate / z_up：4 维</span>
				<span class="op-arrow">→</span>
				<span class="sum-pill">h：4 维</span>
				<span class="op-arrow">→</span>
				<span class="sum-pill">y：3 维</span>
			</div>
			<div class="insight">
				<strong>本示例读数：</strong>
				门控输出中第 {positiveDims.join('、')} 维为正，第 {negativeDims.join('、')} 维为负；负值经 SiLU 后被压到接近
				0，对应内容在逐元素相乘时明显减弱。最终下投影得到 y = {vecText(out)}。
			</div>
			<div class="param-box">
				<div class="param-title">Qwen2.5-0.5B 中的实际尺寸</div>
				<p>
					每个 MLP 的维度路径为 896 → 4864 → 896：W_gate、W_up 均为 896×4864，W_down 为 4864×896，三个矩阵合计约
					1,307 万参数/层（3 × 896 × 4864 = 13,074,432），24 层重复同一结构。三个投影均无偏置；门控分支先经
					SiLU，再与内容分支逐元素相乘，最后经下投影回到 896 维并参与残差相加。
				</p>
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
		<span class="ctrl-hint">点击上方步骤可切换；每个步骤内的动画会自动循环，也可点击“重播”。</span>
	</div>
	<div class="source-note">数值为 3 → 4 → 3 的小规模教学示例；Qwen2.5-0.5B 实际维度为 896 → 4864 → 896。</div>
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
		font-size: 0.74rem;
		font-weight: 600;
		white-space: nowrap;

		:global(.katex) {
			font-size: 1em;
			line-height: 1;
		}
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
		min-height: 14rem;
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

	.matrix-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: center;
		gap: 0.55rem;
		margin-top: 0.55rem;
	}

	.op-arrow {
		color: theme('colors.gray.400');
		font-size: 1rem;
		font-weight: 600;
	}

	.weight-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: center;
		gap: 0.5rem;
		margin-top: 0.65rem;
		padding-top: 0.55rem;
		border-top: 1px dashed theme('colors.gray.200');
	}

	.mini-label {
		font-size: 0.7rem;
		color: theme('colors.gray.500');
	}

	.stage-note {
		margin: 0.6rem 0 0 !important;
		font-size: 0.82rem !important;
		line-height: 1.65 !important;
		color: theme('colors.gray.600') !important;
	}

	.sum-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.35rem;
		margin-top: 0.55rem;
		justify-content: center;
	}

	.sum-pill {
		padding: 0.16rem 0.45rem;
		border-radius: 999px;
		background: rgba(124, 58, 237, 0.08);
		color: theme('colors.purple.700');
		font-size: 0.7rem;
		font-weight: 500;

		strong {
			color: theme('colors.violet.700');
		}
	}

	.insight {
		margin-top: 0.6rem;
		padding: 0.5rem 0.65rem;
		border-radius: 0.4rem;
		border-left: 3px solid theme('colors.violet.400');
		background: rgba(124, 58, 237, 0.055);
		font-size: 0.82rem;
		line-height: 1.65;
		color: theme('colors.gray.600');

		strong {
			color: theme('colors.violet.700');
		}
	}

	.param-box {
		margin-top: 0.6rem;
		padding: 0.55rem 0.65rem;
		border: 1px solid rgba(245, 158, 11, 0.28);
		border-radius: 0.42rem;
		background: rgba(255, 251, 235, 0.72);

		p {
			margin: 0 !important;
			font-size: 0.8rem !important;
			line-height: 1.65 !important;
			color: theme('colors.gray.600') !important;
		}
	}

	.param-title {
		margin-bottom: 0.2rem;
		font-size: 0.78rem;
		font-weight: 700;
		color: theme('colors.amber.700');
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

	.source-note {
		margin-top: 0.45rem;
		font-size: 0.68rem;
		color: theme('colors.gray.400');
		text-align: right;
	}

	@media (max-width: 720px) {
		.lab-head {
			flex-direction: column;
		}
		.ctrl-hint {
			margin-left: 0;
			width: 100%;
		}
	}
</style>
