<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import Katex from '~/utils/Katex.svelte';

	const X = [1.5, -2.0, 0.5, 3.0];
	const EPS = 1e-6;
	const SQUARES = X.map((v) => v * v);
	const SUM_SQ = SQUARES.reduce((a, b) => a + b, 0);
	const MEAN_SQ = SUM_SQ / X.length;
	const RMS = Math.sqrt(MEAN_SQ + EPS);
	const X_HAT = X.map((v) => v / RMS);
	const GAMMA = [1.2, 0.8, 1.0, 0.9];

	const LN_MEAN = X.reduce((a, b) => a + b, 0) / X.length;
	const LN_VAR = X.reduce((a, b) => a + (b - LN_MEAN) ** 2, 0) / X.length;
	const LN_STD = Math.sqrt(LN_VAR + EPS);
	const LN_OUT = X.map((v) => (v - LN_MEAN) / LN_STD);

	const STAGES = [
		{
			label: '输入向量',
			formula: '\\mathrm{RMSNorm}(x)_i = \\dfrac{x_i}{\\sqrt{\\frac{1}{d}\\sum_{j=1}^{d} x_j^2 + \\varepsilon}}\\cdot\\gamma_i'
		},
		{
			label: '逐元素平方',
			formula: 's_i = x_i^2, \\qquad S = \\sum_{j=1}^{d} x_j^2'
		},
		{
			label: '求均值并开方',
			formula: '\\mathrm{RMS}(x) = \\sqrt{\\frac{S}{d} + \\varepsilon}, \\qquad \\varepsilon = 10^{-6}'
		},
		{
			label: '缩放并乘 γ',
			formula: '\\hat{x}_i = \\frac{x_i}{\\mathrm{RMS}(x)}, \\qquad y_i = \\hat{x}_i \\cdot \\gamma_i'
		},
		{
			label: '与 LayerNorm 对比',
			formula: '\\mathrm{LayerNorm}(x)_i = \\frac{x_i - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}}\\,\\gamma_i + \\beta_i'
		}
	];

	let stage = 0;
	let frame = 0;
	let useGamma = false;
	let timer: ReturnType<typeof setInterval> | undefined;

	onMount(() => {
		timer = setInterval(() => {
			frame += 1;
		}, 1200);
	});

	onDestroy(() => {
		if (timer) clearInterval(timer);
	});

	let prevStage = -1;
	let elemIdx = 0;
	let calcIdx = 0;
	let gamma = [1, 1, 1, 1];
	let y = X_HAT.slice();
	let yMax = 1;

	$: if (stage !== prevStage) {
		prevStage = stage;
		frame = 0;
	}

	$: elemIdx = frame % X.length;
	$: calcIdx = frame % 4;
	$: gamma = useGamma ? GAMMA : [1, 1, 1, 1];
	$: y = X_HAT.map((v, i) => v * gamma[i]);
	$: yMax = Math.max(...y.map((v) => Math.abs(v)));

	const fmt = (v: number, digits = 3) => `${v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)}`;
	const pct = (v: number, maxAbs: number) => Math.max(3, Math.min(100, (Math.abs(v) / maxAbs) * 100));
	const xMax = Math.max(...X.map((v) => Math.abs(v)));
	const lnMax = Math.max(...LN_OUT.map((v) => Math.abs(v)));
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互实验 · 每个子层前的归一化</div>
			<h4>RMSNorm：把向量尺度拉回稳定范围</h4>
		</div>
		<div class="dims-badge">示例：4 维向量（实际 896 维）</div>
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
					<span class="anim-subtitle">x 的四个分量有正有负、绝对大小不同</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="vec-rows">
					{#each X as v, i}
						<div class="vec-row" class:active={i === elemIdx}>
							<span class="idx">x<sub>{i + 1}</sub></span>
							<div class="bar-track">
								<i class:neg={v < 0} style={`width:${pct(v, xMax)}%`}></i>
							</div>
							<span class="val">{fmt(v, 2)}</span>
						</div>
					{/each}
				</div>
				<div class="insight">
					<strong>要解决的问题：</strong>
					经过前一层累加、矩阵乘法与残差相加后，不同词元向量的数值尺度可能忽大忽小。数值过大容易让 softmax
					进入饱和区、梯度不稳，因此每个子层计算前都会先做一次 RMSNorm。它只对“这一个词元”自己的 896
					维向量做缩放，不跨词元、也不跨样本统计。
				</div>
			</div>
		{:else if stage === 1}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">先把每个分量平方，消除负号并放大较大分量</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="square-list">
					{#each X as v, i}
						<div class="square-row" class:active={i === elemIdx} class:done={i < elemIdx}>
							<span class="sq-formula">x<sub>{i + 1}</sub> = {fmt(v, 1)}</span>
							<span class="sq-arrow">² →</span>
							<span class="sq-val">{fmt(SQUARES[i], 2)}</span>
						</div>
					{/each}
				</div>
				<div class="sum-strip">
					<span>平方和 S = 2.25 + 4.00 + 0.25 + 9.00 = <strong>{fmt(SUM_SQ, 2)}</strong></span>
				</div>
				<p class="anim-caption">
					平方的作用是只看“大小”而不看“正负”，同时让大数值的贡献更突出；这一步和分母里的求和是同一套数据。
				</p>
			</div>
		{:else if stage === 2}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">平方和除以维度，加上 ε 后开方，得到一个标量 RMS</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="calc-chain">
					<div class="calc-tile" class:active={calcIdx === 0}>
						<span class="tile-label">平方和 S</span>
						<strong>{fmt(SUM_SQ, 2)}</strong>
						<small>四项平方相加</small>
					</div>
					<span class="calc-op">÷ 4</span>
					<div class="calc-tile" class:active={calcIdx === 1}>
						<span class="tile-label">均值 S / d</span>
						<strong>{fmt(MEAN_SQ, 3)}</strong>
						<small>d = 4</small>
					</div>
					<span class="calc-op">+ ε</span>
					<div class="calc-tile" class:active={calcIdx === 2}>
						<span class="tile-label">加 eps</span>
						<strong>{fmt(MEAN_SQ + EPS, 6)}</strong>
						<small>防止除零</small>
					</div>
					<span class="calc-op">√</span>
					<div class="calc-tile result" class:active={calcIdx === 3}>
						<span class="tile-label">RMS(x)</span>
						<strong>{fmt(RMS, 3)}</strong>
						<small>整个向量共用的缩放因子</small>
					</div>
				</div>
				<div class="insight">
					<strong>“均方根”的含义：</strong>
					先取平方的均值（Mean Square），再开根号（Root），就得到 RMS。它衡量这个向量分量的典型幅度。ε 通常取
					1e-6，只为了避免所有分量恰好为 0 时除以 0；对结果的影响很小。
				</div>
			</div>
		{:else if stage === 3}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">每个分量除以 RMS，再乘以可学习的 γ</span>
					<button class="anim-toggle" class:on={useGamma} on:click={() => (useGamma = !useGamma)}>
						{useGamma ? 'γ 已启用（可学习缩放）' : '当前 γ = 全 1，点击启用示例 γ'}
					</button>
				</div>
				<div class="norm-rows">
					{#each X as v, i}
						<div class="norm-row" class:active={i === elemIdx}>
							<span class="idx">i = {i + 1}</span>
							<span class="norm-step">{fmt(v, 2)} ÷ {fmt(RMS, 3)} = {fmt(X_HAT[i], 3)}</span>
							<span class="norm-arrow">× γ<sub>{i + 1}</sub>={fmt(gamma[i], 1)} →</span>
							<span class="norm-out">{fmt(y[i], 3)}</span>
						</div>
					{/each}
				</div>
				<div class="vec-rows compact">
					{#each y as v, i}
						<div class="vec-row" class:active={i === elemIdx}>
							<span class="idx">y<sub>{i + 1}</sub></span>
							<div class="bar-track">
								<i class:neg={v < 0} style={`width:${pct(v, yMax)}%`}></i>
							</div>
							<span class="val">{fmt(v, 3)}</span>
						</div>
					{/each}
				</div>
				<p class="anim-caption">
					γ 是维度为 896 的可学习向量，初始化全为 1，训练中由模型自己决定每个特征是否需要放大或缩小。推理时它已经是固定权重；Qwen2.5
					中 RMSNorm 位于每个模块的注意力前、MLP 前和最终输出前，共 2 × 24 + 1 = 49 次。
				</p>
			</div>
		{:else}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>对照图例</span>
					<span class="anim-subtitle">同样的输入 x，RMSNorm 与 LayerNorm 的输出差异</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重置</button>
				</div>
				<div class="compare-grid">
					<div class="compare-col">
						<div class="col-head rms-head">RMSNorm（不减均值）</div>
						<div class="col-sub">除以 RMS = {fmt(RMS, 3)}，γ = 1</div>
						{#each X_HAT as v, i}
							<div class="cmp-row" class:active={i === elemIdx}>
								<span>x<sub>{i + 1}</sub> = {fmt(X[i], 1)}</span>
								<div class="bar-track">
									<i class:neg={v < 0} style={`width:${pct(v, yMax)}%`}></i>
								</div>
								<strong>{fmt(v, 3)}</strong>
							</div>
						{/each}
					</div>
					<div class="compare-col">
						<div class="col-head ln-head">LayerNorm（减均值）</div>
						<div class="col-sub">μ = {fmt(LN_MEAN, 2)}，σ = {fmt(LN_STD, 3)}，β = 0</div>
						{#each LN_OUT as v, i}
							<div class="cmp-row" class:active={i === elemIdx}>
								<span>x<sub>{i + 1}</sub> = {fmt(X[i], 1)}</span>
								<div class="bar-track">
									<i class:neg={v < 0} style={`width:${pct(v, lnMax)}%`}></i>
								</div>
								<strong>{fmt(v, 3)}</strong>
							</div>
						{/each}
					</div>
				</div>
				<div class="insight">
					<strong>核心区别：</strong>
					LayerNorm 先把向量平移到均值 0，再除以标准差，并附加逐元素偏置 β；RMSNorm 不做减均值，只按均方根缩放，也去掉
					β，因此少一次求均值和一次减法，计算更省、更容易并行。对很多现代大模型而言，这种简化几乎不损失效果，却更适配深层堆叠。两种方法都对每个词元独立计算。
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
		<span class="ctrl-hint">示例数值便于手算：RMS = √3.875 ≈ 1.9685。</span>
	</div>

	<div class="footnote">真实 Qwen2.5-0.5B 中 d = 896，ε = 1e-6，γ 为 896 维可学习向量；上例为便于观察缩成 4 维，并略去高精度舍入。</div>
</div>

<style lang="scss">
	.lab-card {
		margin: 1rem 0 1.4rem;
		padding: 1rem 1.1rem 0.9rem;
		border: 1px solid rgba(16, 185, 129, 0.22);
		border-radius: 0.65rem;
		background: linear-gradient(180deg, rgba(236, 253, 245, 0.72), rgba(255, 255, 255, 0.96));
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
		color: theme('colors.emerald.700');
		font-weight: 600;
	}
	.dims-badge {
		flex-shrink: 0;
		display: inline-flex;
		align-items: center;
		padding: 0.25rem 0.55rem;
		border-radius: 999px;
		background: rgba(16, 185, 129, 0.12);
		color: theme('colors.emerald.700');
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
			border-color: theme('colors.emerald.300');
			color: theme('colors.emerald.700');
		}
		&.active {
			background: rgba(16, 185, 129, 0.12);
			border-color: rgba(16, 185, 129, 0.4);
			color: theme('colors.emerald.800');
			.stage-num {
				background: theme('colors.emerald.600');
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
		border: 1px dashed rgba(16, 185, 129, 0.3);
		border-radius: 0.55rem;
		background: linear-gradient(135deg, rgba(236, 253, 245, 0.82), rgba(255, 255, 255, 0.92));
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
		color: theme('colors.emerald.800');
	}
	.live-dot {
		width: 0.42rem;
		height: 0.42rem;
		border-radius: 999px;
		background: theme('colors.emerald.500');
		animation: livePulse 1.5s ease-in-out infinite;
	}
	.anim-subtitle {
		color: theme('colors.gray.600');
		font-weight: 500;
	}
	.anim-replay {
		margin-left: auto;
		padding: 0.1rem 0.4rem;
		border: 1px solid rgba(16, 185, 129, 0.3);
		border-radius: 999px;
		background: rgba(255, 255, 255, 0.8);
		color: theme('colors.emerald.700');
		font-size: 0.65rem;
		cursor: pointer;
		&:hover {
			background: rgba(16, 185, 129, 0.1);
		}
	}
	.anim-toggle {
		margin-left: auto;
		padding: 0.14rem 0.48rem;
		border: 1px solid rgba(16, 185, 129, 0.3);
		border-radius: 999px;
		background: rgba(255, 255, 255, 0.8);
		color: theme('colors.emerald.700');
		font-size: 0.64rem;
		font-weight: 600;
		cursor: pointer;
		&.on {
			background: theme('colors.emerald.600');
			border-color: theme('colors.emerald.600');
			color: #fff;
		}
	}
	.vec-rows {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		max-width: 38rem;
		margin: 0 auto;
		&.compact {
			margin-top: 0.5rem;
			gap: 0.22rem;
		}
	}
	.vec-row {
		display: grid;
		grid-template-columns: 2.2rem minmax(0, 1fr) 3.1rem;
		align-items: center;
		gap: 0.45rem;
		padding: 0.22rem 0.35rem;
		border: 1px solid rgba(148, 163, 184, 0.18);
		border-radius: 0.36rem;
		background: rgba(255, 255, 255, 0.7);
		opacity: 0.65;
		transition: all 0.25s;
		&.active {
			opacity: 1;
			border-color: rgba(16, 185, 129, 0.45);
			background: #fff;
			box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.1);
		}
		.idx {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.68rem;
			font-weight: 600;
			color: theme('colors.gray.600');
		}
		.val {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.7rem;
			font-weight: 600;
			color: theme('colors.gray.700');
			text-align: right;
		}
	}
	.bar-track {
		height: 0.55rem;
		border-radius: 999px;
		background: rgba(148, 163, 184, 0.16);
		overflow: hidden;
		i {
			display: block;
			height: 100%;
			border-radius: 999px;
			background: linear-gradient(90deg, #34d399, #059669);
			transition: width 0.3s ease;
			&.neg {
				background: linear-gradient(90deg, #fca5a5, #dc2626);
			}
		}
	}
	.square-list {
		display: grid;
		grid-template-columns: repeat(4, minmax(0, 1fr));
		gap: 0.3rem;
	}
	.square-row {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.1rem;
		padding: 0.4rem 0.3rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.7);
		opacity: 0.55;
		transition: all 0.25s;
		.sq-formula {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.64rem;
			color: theme('colors.gray.500');
		}
		.sq-arrow {
			font-size: 0.62rem;
			color: theme('colors.emerald.600');
		}
		.sq-val {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.9rem;
			font-weight: 700;
			color: theme('colors.emerald.800');
		}
		&.done {
			opacity: 0.85;
			border-color: rgba(16, 185, 129, 0.25);
		}
		&.active {
			opacity: 1;
			transform: translateY(-2px);
			border-color: rgba(16, 185, 129, 0.5);
			box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.12);
			background: #fff;
		}
	}
	.sum-strip {
		margin-top: 0.45rem;
		padding: 0.34rem 0.5rem;
		text-align: center;
		border-radius: 0.38rem;
		background: rgba(255, 255, 255, 0.76);
		border: 1px solid rgba(16, 185, 129, 0.2);
		font-size: 0.72rem;
		color: theme('colors.gray.600');
		strong {
			color: theme('colors.emerald.800');
		}
	}
	.anim-caption {
		margin: 0.45rem 0 0;
		font-size: 0.7rem;
		line-height: 1.55;
		color: theme('colors.gray.600');
	}
	.calc-chain {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		justify-content: center;
		gap: 0.3rem;
	}
	.calc-tile {
		flex: 1 1 6.5rem;
		min-width: 6rem;
		display: flex;
		flex-direction: column;
		gap: 0.08rem;
		padding: 0.42rem 0.45rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.76);
		opacity: 0.6;
		transition: all 0.25s;
		.tile-label {
			font-size: 0.62rem;
			color: theme('colors.gray.500');
			font-weight: 600;
		}
		strong {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.9rem;
			color: theme('colors.gray.700');
		}
		small {
			font-size: 0.58rem;
			color: theme('colors.gray.400');
		}
		&.result {
			border-color: rgba(16, 185, 129, 0.32);
			background: rgba(236, 253, 245, 0.82);
			strong {
				color: theme('colors.emerald.800');
			}
		}
		&.active {
			opacity: 1;
			transform: translateY(-2px);
			border-color: rgba(16, 185, 129, 0.55);
			box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.12);
			background: #fff;
		}
	}
	.calc-op {
		align-self: center;
		font-size: 0.68rem;
		font-weight: 600;
		color: theme('colors.emerald.600');
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
	}
	.norm-rows {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}
	.norm-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.35rem;
		padding: 0.26rem 0.4rem;
		border: 1px solid rgba(148, 163, 184, 0.18);
		border-radius: 0.36rem;
		background: rgba(255, 255, 255, 0.68);
		opacity: 0.6;
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.66rem;
		transition: all 0.25s;
		.idx {
			color: theme('colors.gray.500');
			width: 2.8rem;
		}
		.norm-step {
			color: theme('colors.gray.700');
		}
		.norm-arrow {
			color: theme('colors.emerald.600');
		}
		.norm-out {
			font-weight: 700;
			color: theme('colors.emerald.800');
		}
		&.active {
			opacity: 1;
			border-color: rgba(16, 185, 129, 0.45);
			background: #fff;
			box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.1);
		}
	}
	.insight {
		margin-top: 0.55rem;
		padding: 0.5rem 0.65rem;
		border-radius: 0.4rem;
		border-left: 3px solid theme('colors.emerald.400');
		background: rgba(16, 185, 129, 0.055);
		font-size: 0.8rem;
		line-height: 1.65;
		color: theme('colors.gray.600');
		strong {
			color: theme('colors.emerald.800');
		}
	}
	.compare-grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.55rem;
		@media (max-width: 640px) {
			grid-template-columns: 1fr;
		}
	}
	.compare-col {
		padding: 0.45rem 0.5rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.45rem;
		background: rgba(255, 255, 255, 0.75);
	}
	.col-head {
		font-size: 0.76rem;
		font-weight: 700;
		padding-bottom: 0.1rem;
		&.rms-head {
			color: theme('colors.emerald.800');
		}
		&.ln-head {
			color: theme('colors.blue.700');
		}
	}
	.col-sub {
		font-size: 0.62rem;
		color: theme('colors.gray.500');
		margin-bottom: 0.35rem;
	}
	.cmp-row {
		display: grid;
		grid-template-columns: 4.6rem minmax(0, 1fr) 2.8rem;
		align-items: center;
		gap: 0.35rem;
		padding: 0.2rem 0.25rem;
		border-radius: 0.3rem;
		opacity: 0.65;
		transition: all 0.25s;
		span {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.62rem;
			color: theme('colors.gray.500');
		}
		strong {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.68rem;
			color: theme('colors.gray.700');
			text-align: right;
		}
		&.active {
			opacity: 1;
			background: rgba(16, 185, 129, 0.08);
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
			border-color: theme('colors.emerald.400');
			color: theme('colors.emerald.700');
		}
		&:disabled {
			opacity: 0.4;
			cursor: not-allowed;
		}
		&.primary {
			background: theme('colors.emerald.600');
			border-color: theme('colors.emerald.600');
			color: #fff;
			&:hover:not(:disabled) {
				background: theme('colors.emerald.700');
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
			box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4);
			opacity: 1;
		}
		50% {
			box-shadow: 0 0 0 5px rgba(16, 185, 129, 0);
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
		.square-list {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}
</style>
