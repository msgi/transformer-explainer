<script lang="ts">
	import { onDestroy, onMount } from 'svelte';

	export let stage: number;
	export let x: number[];
	export let gatePre: number[];
	export let upPre: number[];
	export let gateAct: number[];
	export let hidden: number[];
	export let out: number[];
	export let wGate: number[][];
	export let wUp: number[][];
	export let wDown: number[][];

	const STAGE_TITLES = [
		'双分支投影：x → z_gate / z_up',
		'SiLU 门控：z → σ(z) → z·σ(z)',
		'逐元素相乘：g ⊙ u → h',
		'下投影：h × W_down → y',
		'完整计算路径：3 → 4 → 4 → 3'
	];
	const SUB_FRAMES = [5, 5, 5, 4, 4];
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

	let prevStage = -1;
	$: if (stage !== prevStage) {
		prevStage = stage;
		frame = 0;
	}
	$: subframe = frame % (SUB_FRAMES[stage] ?? 1);

	const fmt = (value: number, digits = 2) => {
		const rounded = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
		return `${rounded < 0 ? '−' : ''}${Math.abs(rounded).toFixed(digits)}`;
	};
	const paren = (value: number, digits = 2) => (value < 0 ? `(${fmt(value, digits)})` : fmt(value, digits));
	const vecText = (values: number[], digits = 2) => `[${values.map((v) => fmt(v, digits)).join(', ')}]`;
	const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

	// Stage 0: 双分支投影
	$: s0Active = Math.min(subframe, 3);
	$: s0Done = subframe >= 4;
	$: s0GateTerms = x.map((xv, k) => `${paren(xv)}×${paren(wGate[k][s0Active])}`).join(' + ');
	$: s0UpTerms = x.map((xv, k) => `${paren(xv)}×${paren(wUp[k][s0Active])}`).join(' + ');

	// Stage 1: SiLU 曲线与逐维激活
	$: s1Active = Math.min(subframe, 3);
	$: s1Done = subframe >= 4;
	$: s1Z = gatePre[s1Active];
	$: s1Sig = sigmoid(s1Z);
	$: s1Val = gateAct[s1Active];
	$: s1ExpText = s1Z >= 0 ? `−${fmt(s1Z)}` : `+${fmt(-s1Z)}`;

	const Z_MIN = -3;
	const Z_MAX = 3;
	const Y_MIN = -0.5;
	const Y_MAX = 3.0;
	const graphX = (z: number) => 38 + ((z - Z_MIN) / (Z_MAX - Z_MIN)) * 258;
	const graphY = (v: number) => 151 - ((v - Y_MIN) / (Y_MAX - Y_MIN)) * 132;
	const silu = (z: number) => z * sigmoid(z);
	const curvePath = Array.from({ length: 61 }, (_, i) => {
		const z = Z_MIN + ((Z_MAX - Z_MIN) * i) / 60;
		const px = graphX(z).toFixed(1);
		const py = graphY(silu(z)).toFixed(1);
		return `${i === 0 ? 'M' : 'L'}${px} ${py}`;
	}).join(' ');
	$: curvePoints = gatePre.map((z, i) => ({
		x: graphX(z),
		y: graphY(gateAct[i]),
		active: i === s1Active && !s1Done,
		done: s1Done || i <= s1Active
	}));

	// Stage 2: 逐元素相乘
	$: s2Active = Math.min(subframe, 3);
	$: s2Complete = subframe >= 4;

	// Stage 3: 下投影
	$: s3Active = Math.min(subframe, 2);
	$: s3Done = subframe >= 3;
	$: s3Terms = hidden.map((hv, k) => `${paren(hv)}×${paren(wDown[k][s3Active])}`).join(' + ');

	// Stage 4: 完整路径
	$: s4Block = subframe % 4;
</script>

<div class="anim-panel">
	<div class="anim-head">
		<span class="anim-title"><span class="live-dot"></span>动画演示</span>
		<span class="anim-subtitle">{STAGE_TITLES[stage]}</span>
		<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
	</div>

	{#if stage === 0}
		<div class="anim-body proj-anim">
			<div class="proj-flow">
				<div class="x-block">
					<span class="block-label">输入 x（3 维）</span>
					<div class="cells">
						{#each x as val}
							<span class="cell x">{fmt(val)}</span>
						{/each}
					</div>
					<small>x = {vecText(x)}</small>
				</div>
				<div class="proj-lanes">
					<div class="proj-lane gate">
						<div class="lane-head">
							<span>门控分支</span>
							<code>z_gate = x·W_gate</code>
						</div>
						<div class="lane-body">
							<span class="flow-track"><span class="flow-dot"></span></span>
							<div class="cells">
								{#each gatePre as val, j}
									<span class="cell gate" class:active={!s0Done && j === s0Active} class:complete={s0Done}>
										{fmt(val)}
									</span>
								{/each}
							</div>
						</div>
					</div>
					<div class="proj-lane up">
						<div class="lane-head">
							<span>内容分支</span>
							<code>z_up = x·W_up</code>
						</div>
						<div class="lane-body">
							<span class="flow-track"><span class="flow-dot"></span></span>
							<div class="cells">
								{#each upPre as val, j}
									<span class="cell up" class:active={!s0Done && j === s0Active} class:complete={s0Done}>
										{fmt(val)}
									</span>
								{/each}
							</div>
						</div>
					</div>
				</div>
			</div>
			<div class="calc-box">
				{#if s0Done}
					<span class="calc-tag">投影完成</span>
					<code class="gate-text">z_gate = {vecText(gatePre)}</code>
					<code class="up-text">z_up = {vecText(upPre)}</code>
				{:else}
					<div class="calc-line">
						<span class="calc-tag gate-tag">第 {s0Active + 1} 维</span>
						<code class="gate-text">z_gate[{s0Active + 1}] = {s0GateTerms} = {fmt(gatePre[s0Active])}</code>
					</div>
					<div class="calc-line">
						<span class="calc-tag up-tag">第 {s0Active + 1} 维</span>
						<code class="up-text">z_up[{s0Active + 1}] = {s0UpTerms} = {fmt(upPre[s0Active])}</code>
					</div>
				{/if}
			</div>
			<p class="anim-caption">
				同一个输入 x 同时进入两条线性分支：门控分支得到 z_gate，内容分支得到 z_up；两个分支都把 3 维输入扩展到 4 维。
			</p>
		</div>
	{:else if stage === 1}
		<div class="anim-body silu-anim">
			<div class="silu-layout">
				<div class="curve-card">
					<svg viewBox="0 0 320 184" role="img" aria-label="SiLU 函数曲线">
						<line class="axis" x1="32" y1={graphY(0)} x2="306" y2={graphY(0)} />
						<line class="axis" x1={graphX(0)} y1="16" x2={graphX(0)} y2="160" />
						<text class="axis-label" x="167" y="177" text-anchor="middle">门控预激活 z</text>
						<text class="axis-label" x="8" y="26">SiLU(z)</text>
						<line class="axis-tick" x1={graphX(-2)} y1={graphY(0) - 3} x2={graphX(-2)} y2={graphY(0) + 3} />
						<line class="axis-tick" x1={graphX(2)} y1={graphY(0) - 3} x2={graphX(2)} y2={graphY(0) + 3} />
						<text class="tick-label" x={graphX(-2)} y={graphY(0) - 5} text-anchor="middle">−2</text>
						<text class="tick-label" x={graphX(2)} y={graphY(0) - 5} text-anchor="middle">2</text>
						<path class="silu-curve" d={curvePath} />
						{#each curvePoints as point, i}
							<circle
								class="data-point"
								class:active={point.active}
								class:done={point.done}
								cx={point.x}
								cy={point.y}
								r={point.active ? 6 : 4}
							/>
							<text
								class="point-label"
								class:active={point.active}
								x={point.x}
								y={point.y > graphY(0) ? point.y + 15 : point.y - 10}
								text-anchor="middle"
							>
								{i + 1}
							</text>
						{/each}
					</svg>
					<div class="curve-readout">
						<samp>
							σ({fmt(s1Z)}) = 1 / (1 + e<sup>{s1ExpText}</sup>) = {fmt(s1Sig, 3)}
						</samp>
						<samp>SiLU({fmt(s1Z)}) = {fmt(s1Z)} × {fmt(s1Sig, 3)} = <strong>{fmt(s1Val, 3)}</strong></samp>
					</div>
				</div>
				<div class="silu-table">
					<div class="st-row st-head">
						<span>维度</span>
						<span>z_gate</span>
						<span>σ(z)</span>
						<span>SiLU(z)</span>
					</div>
					{#each gatePre as z, i}
						<div
							class="st-row"
							class:active={!s1Done && i === s1Active}
							class:complete={s1Done}
						>
							<span class="dim-tag">k={i + 1}</span>
							<code>{fmt(z)}</code>
							<code>{fmt(sigmoid(z), 3)}</code>
							<strong>{fmt(gateAct[i], 3)}</strong>
						</div>
					{/each}
				</div>
			</div>
			<p class="anim-caption">
				SiLU 把每个预激活值 z 乘以它的 Sigmoid：正半轴近似保留并平滑放大，负半轴不会被硬截断为 0，而是保留一个接近 0 的负值。
			</p>
		</div>
	{:else if stage === 2}
		<div class="anim-body mul-anim">
			<div class="mul-rows">
				<div class="mul-row mul-head">
					<span>维度</span>
					<span class="gate-head">门控 g = SiLU(z_gate)</span>
					<span></span>
					<span class="up-head">内容 u = z_up</span>
					<span></span>
					<span class="hidden-head">隐藏 h = g ⊙ u</span>
				</div>
				{#each gateAct as g, i}
					{@const revealed = i <= subframe}
					<div
						class="mul-row"
						class:active={!s2Complete && i === s2Active}
						class:done={s2Complete}
					>
						<span class="dim-tag">k={i + 1}</span>
						<span class="cell gate">{fmt(g)}</span>
						<span class="mul-sign">×</span>
						<span class="cell up">{fmt(upPre[i])}</span>
						<span class="mul-sign">=</span>
						<span class="cell hidden" class:shown={revealed}>{revealed ? fmt(hidden[i]) : '—'}</span>
					</div>
				{/each}
			</div>
			<div class="calc-box">
				{#if s2Complete}
					<span class="calc-tag">逐元素乘积</span>
					<code class="gate-text">{vecText(gateAct)}</code>
					<span class="mul-sign">⊙</span>
					<code class="up-text">{vecText(upPre)}</code>
					<span class="mul-sign">=</span>
					<code class="hidden-text">{vecText(hidden)}</code>
				{:else}
					<span class="calc-tag">第 {s2Active + 1} 维</span>
					<code class="hidden-text">
						h[{s2Active + 1}] = {fmt(gateAct[s2Active])} × {fmt(upPre[s2Active])} = {fmt(hidden[s2Active])}
					</code>
				{/if}
			</div>
			<p class="anim-caption">
				gate 与 up 按相同维度逐项相乘：每个维度独立决定该通道保留多少内容。正的门控放大或保留信号，负的门控会削弱内容并反转符号。
			</p>
		</div>
	{:else if stage === 3}
		<div class="anim-body down-anim">
			<div class="down-flow">
				<div class="vec-block">
					<span class="block-label">隐藏状态 h（4 维）</span>
					<div class="cells">
						{#each hidden as val}
							<span class="cell hidden">{fmt(val)}</span>
						{/each}
					</div>
					<small>h = g ⊙ u</small>
				</div>
				<div class="down-middle">
					<div class="calc-box down-calc">
						{#if s3Done}
							<span class="calc-tag">下投影完成</span>
							<code class="out-text">y = {vecText(out)}</code>
						{:else}
							<span class="calc-tag">输出第 {s3Active + 1} 维</span>
							<code class="out-text">
								y[{s3Active + 1}] = {s3Terms} = {fmt(out[s3Active])}
							</code>
						{/if}
					</div>
					<span class="flow-track wide"><span class="flow-dot"></span></span>
				</div>
				<div class="vec-block out-block">
					<span class="block-label">输出 y（3 维）</span>
					<div class="cells">
						{#each out as val, i}
							<span
								class="cell out"
								class:active={!s3Done && i === s3Active}
								class:pending={!s3Done && i > s3Active}
								class:complete={s3Done}
							>
								{fmt(val)}
							</span>
						{/each}
					</div>
					<small>y = h·W_down</small>
				</div>
			</div>
			<p class="anim-caption">
				下投影矩阵 W_down 为 4×3：每个输出维度都取 h 的 4 个分量与对应列权重的加权和，把 4 维隐藏表示混合回 3 维模型空间。
			</p>
		</div>
	{:else}
		<div class="anim-body summary-anim">
			<div class="pipeline">
				<div class="pipe-block" class:active={s4Block === 0}>
					<span class="pipe-label">输入 x</span>
					<div class="cells small">
						{#each x as val}
							<span class="cell x">{fmt(val)}</span>
						{/each}
					</div>
					<small>3 维</small>
				</div>
				<div class="pipe-arrow"><span class="flow-track"><span class="flow-dot"></span></span></div>
				<div class="pipe-block branch" class:active={s4Block === 1}>
					<span class="pipe-label">双分支投影</span>
					<div class="branch-row gate">
						<span>门控</span>
						<div class="cells small">
							{#each gatePre as val}
								<span class="cell gate">{fmt(val)}</span>
							{/each}
						</div>
					</div>
					<div class="branch-row up">
						<span>内容</span>
						<div class="cells small">
							{#each upPre as val}
								<span class="cell up">{fmt(val)}</span>
							{/each}
						</div>
					</div>
					<small>3 → 4 维</small>
				</div>
				<div class="pipe-arrow"><span class="flow-track"><span class="flow-dot"></span></span></div>
				<div class="pipe-block" class:active={s4Block === 2}>
					<span class="pipe-label">SiLU(z_gate) ⊙ z_up</span>
					<div class="branch-row gate-act">
						<span>门控</span>
						<div class="cells small">
							{#each gateAct as val}
								<span class="cell gate">{fmt(val)}</span>
							{/each}
						</div>
					</div>
					<div class="branch-row hidden">
						<span>h</span>
						<div class="cells small">
							{#each hidden as val}
								<span class="cell hidden">{fmt(val)}</span>
							{/each}
						</div>
					</div>
					<small>逐元素相乘 · 4 维</small>
				</div>
				<div class="pipe-arrow"><span class="flow-track"><span class="flow-dot"></span></span></div>
				<div class="pipe-block output" class:active={s4Block === 3}>
					<span class="pipe-label">输出 y</span>
					<div class="cells small">
						{#each out as val}
							<span class="cell out">{fmt(val)}</span>
						{/each}
					</div>
					<small>4 → 3 维</small>
				</div>
			</div>
			<p class="anim-caption">
				完整路径：x 分别投影为门控值与内容值，门控经 SiLU 激活后与内容逐元素相乘，再由 W_down 投影回模型维度。
			</p>
		</div>
	{/if}
</div>

<style lang="scss">
	.anim-panel {
		margin: 0.45rem 0 0.65rem;
		padding: 0.55rem 0.65rem 0.6rem;
		border: 1px dashed rgba(124, 58, 237, 0.28);
		border-radius: 0.55rem;
		background: linear-gradient(135deg, rgba(245, 243, 255, 0.85), rgba(255, 255, 255, 0.92));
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
		transition: background 0.15s, border-color 0.15s;

		&:hover {
			background: rgba(124, 58, 237, 0.1);
			border-color: rgba(124, 58, 237, 0.5);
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
		color: #c4b5fd;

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

	.block-label {
		font-size: 0.66rem;
		font-weight: 600;
		color: theme('colors.gray.600');
		white-space: nowrap;
	}

	.cells {
		display: flex;
		flex-wrap: wrap;
		gap: 2px;

		&.small .cell {
			min-width: 2.05rem;
			padding: 0.12rem 0.18rem;
			font-size: 0.6rem;
		}
	}

	.cell {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		min-width: 2.55rem;
		padding: 0.16rem 0.24rem;
		border: 1px solid rgba(148, 163, 184, 0.28);
		border-radius: 0.26rem;
		background: rgba(255, 255, 255, 0.9);
		color: theme('colors.gray.700');
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.66rem;
		font-weight: 600;
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
		transition: all 0.3s ease;

		&.x {
			border-color: rgba(100, 116, 139, 0.3);
			background: rgba(248, 250, 252, 0.95);
			color: theme('colors.slate.700');
		}
		&.gate {
			border-color: rgba(124, 58, 237, 0.28);
			background: rgba(245, 243, 255, 0.92);
			color: theme('colors.violet.700');
		}
		&.up {
			border-color: rgba(37, 99, 235, 0.28);
			background: rgba(239, 246, 255, 0.92);
			color: theme('colors.blue.700');
		}
		&.hidden {
			border-color: rgba(5, 150, 105, 0.28);
			background: rgba(236, 253, 245, 0.92);
			color: theme('colors.emerald.700');
		}
		&.out {
			border-color: rgba(217, 119, 6, 0.32);
			background: rgba(255, 251, 235, 0.95);
			color: theme('colors.amber.700');
		}

		&.active {
			transform: translateY(-2px) scale(1.04);
			box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.16);
		}
		&.complete {
			box-shadow: 0 0 0 2px rgba(124, 58, 237, 0.1);
		}
		&.hidden {
			&.shown {
				animation: cellPop 0.35s ease;
			}
		}
		&.out {
			&.pending {
				opacity: 0.38;
			}
			&.active {
				transform: translateY(-2px) scale(1.05);
			}
			&.complete {
				box-shadow: 0 0 0 2px rgba(217, 119, 6, 0.12);
			}
		}
	}

	@keyframes cellPop {
		0% {
			transform: scale(0.85);
			opacity: 0.4;
		}
		100% {
			transform: scale(1);
			opacity: 1;
		}
	}

	.calc-box {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.3rem 0.4rem;
		padding: 0.34rem 0.48rem;
		border: 1px solid rgba(148, 163, 184, 0.2);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.78);
		font-size: 0.66rem;
		line-height: 1.5;
	}

	.calc-line {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.3rem;
		width: 100%;
	}

	.calc-tag {
		display: inline-flex;
		align-items: center;
		padding: 0.05rem 0.34rem;
		border-radius: 999px;
		background: rgba(124, 58, 237, 0.1);
		color: theme('colors.violet.700');
		font-size: 0.6rem;
		font-weight: 700;
		white-space: nowrap;

		&.gate-tag {
			background: rgba(124, 58, 237, 0.1);
			color: theme('colors.violet.700');
		}
		&.up-tag {
			background: rgba(37, 99, 235, 0.1);
			color: theme('colors.blue.700');
		}
	}

	.calc-box code {
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.65rem;
		white-space: normal;
		word-break: break-word;
	}

	.gate-text {
		color: theme('colors.violet.700');
	}
	.up-text {
		color: theme('colors.blue.700');
	}
	.hidden-text {
		color: theme('colors.emerald.700');
	}
	.out-text {
		color: theme('colors.amber.700');
	}

	/* Stage 0 */
	.proj-flow {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.55rem;
	}
	.x-block {
		display: inline-flex;
		flex-direction: column;
		gap: 0.2rem;
		padding: 0.35rem 0.45rem;
		border: 1px solid rgba(100, 116, 139, 0.25);
		border-radius: 0.42rem;
		background: rgba(248, 250, 252, 0.95);
		animation: activePulse 1.5s ease-in-out infinite;

		small {
			font-size: 0.6rem;
			color: theme('colors.gray.500');
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		}
	}
	.proj-lanes {
		display: flex;
		flex: 1;
		flex-direction: column;
		gap: 0.32rem;
		min-width: 17rem;
	}
	.proj-lane {
		display: flex;
		flex-direction: column;
		gap: 0.16rem;
		padding: 0.28rem 0.4rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.55);

		&.gate {
			border-color: rgba(124, 58, 237, 0.22);
			.flow-track {
				color: #a78bfa;
			}
		}
		&.up {
			border-color: rgba(37, 99, 235, 0.22);
			.flow-track {
				color: #60a5fa;
			}
		}
	}
	.lane-head {
		display: flex;
		align-items: baseline;
		gap: 0.35rem;
		font-size: 0.64rem;
		font-weight: 700;

		.gate & {
			color: theme('colors.violet.700');
		}
		.up & {
			color: theme('colors.blue.700');
		}
		code {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.6rem;
			font-weight: 500;
			color: theme('colors.gray.500');
		}
	}
	.lane-body {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	@keyframes activePulse {
		0%,
		100% {
			box-shadow: 0 0 0 0 rgba(100, 116, 139, 0.15);
		}
		50% {
			box-shadow: 0 0 0 5px rgba(100, 116, 139, 0);
		}
	}

	/* Stage 1 */
	.silu-layout {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		gap: 0.55rem;
	}
	.curve-card {
		display: flex;
		flex: 1;
		min-width: 17rem;
		flex-direction: column;
		gap: 0.25rem;
		padding: 0.3rem 0.4rem;
		border: 1px solid rgba(124, 58, 237, 0.18);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.76);

		svg {
			width: 100%;
			max-width: 320px;
			height: auto;
			display: block;
			margin: 0 auto;
		}
	}
	.axis {
		stroke: rgba(148, 163, 184, 0.45);
		stroke-width: 1;
	}
	.axis-tick {
		stroke: rgba(148, 163, 184, 0.55);
		stroke-width: 1;
	}
	.axis-label,
	.tick-label {
		font-size: 9px;
		fill: #94a3b8;
	}
	.silu-curve {
		fill: none;
		stroke: #7c3aed;
		stroke-width: 2.2;
		stroke-linecap: round;
	}
	.data-point {
		fill: #c4b5fd;
		stroke: #fff;
		stroke-width: 1.5;
		transition: fill 0.25s, opacity 0.25s;

		&.done {
			fill: #8b5cf6;
		}
		&.active {
			fill: #6d28d9;
			filter: drop-shadow(0 0 4px rgba(109, 40, 217, 0.45));
		}
	}
	.point-label {
		font-size: 9px;
		font-weight: 600;
		fill: #a78bfa;
		opacity: 0.65;

		&.active {
			fill: #5b21b6;
			opacity: 1;
		}
	}
	.curve-readout {
		display: flex;
		flex-direction: column;
		gap: 0.12rem;
		font-size: 0.62rem;
		color: theme('colors.gray.600');

		samp {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			white-space: normal;
		}
		strong {
			color: theme('colors.violet.700');
		}
	}
	.silu-table {
		display: flex;
		flex: 1;
		min-width: 15rem;
		flex-direction: column;
		gap: 0.16rem;
		padding: 0.3rem 0.38rem;
		border: 1px solid rgba(148, 163, 184, 0.18);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.7);
	}
	.st-row {
		display: grid;
		grid-template-columns: 3.2rem 3.3rem 3.3rem 1fr;
		align-items: center;
		gap: 0.3rem;
		padding: 0.18rem 0.25rem;
		border-radius: 0.28rem;
		font-size: 0.66rem;
		color: theme('colors.gray.700');
		transition: background 0.25s, box-shadow 0.25s;

		code {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.65rem;
			color: theme('colors.gray.600');
		}
		strong {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.67rem;
			color: theme('colors.violet.700');
		}
		&.st-head {
			font-size: 0.6rem;
			font-weight: 600;
			color: theme('colors.gray.500');
			border-bottom: 1px dashed rgba(148, 163, 184, 0.25);
			border-radius: 0;
		}
		&.active {
			background: rgba(124, 58, 237, 0.1);
			box-shadow: inset 2px 0 0 #7c3aed;
		}
		&.complete {
			background: rgba(124, 58, 237, 0.035);
		}
	}
	.dim-tag {
		font-size: 0.62rem;
		font-weight: 600;
		color: theme('colors.gray.500');
		white-space: nowrap;
	}

	/* Stage 2 */
	.mul-rows {
		display: flex;
		flex-direction: column;
		gap: 0.16rem;
		padding: 0.3rem 0.4rem;
		border: 1px solid rgba(148, 163, 184, 0.18);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.7);
	}
	.mul-row {
		display: grid;
		grid-template-columns: 2.8rem minmax(0, 1.5fr) 1.1rem minmax(0, 1.2fr) 1.1rem minmax(0, 1.4fr);
		align-items: center;
		justify-content: stretch;
		gap: 0.35rem;
		padding: 0.16rem 0.25rem;
		border-radius: 0.28rem;
		transition: background 0.25s, box-shadow 0.25s;

		&.mul-head {
			font-size: 0.6rem;
			font-weight: 600;
			color: theme('colors.gray.500');
			border-bottom: 1px dashed rgba(148, 163, 184, 0.25);
			border-radius: 0;
			padding-bottom: 0.24rem;
		}
		&.active {
			background: rgba(5, 150, 105, 0.08);
			box-shadow: inset 2px 0 0 #059669;
		}
		&.done {
			background: rgba(5, 150, 105, 0.03);
		}
	}
	.gate-head {
		color: theme('colors.violet.600');
	}
	.up-head {
		color: theme('colors.blue.600');
	}
	.hidden-head {
		color: theme('colors.emerald.600');
	}
	.mul-sign {
		text-align: center;
		font-size: 0.68rem;
		color: theme('colors.gray.400');
		font-weight: 600;
	}
	.mul-row .cell {
		min-width: 0;
		width: 100%;
	}
	.mul-row .cell.hidden:not(.shown) {
		color: transparent;
		background: rgba(148, 163, 184, 0.08);
		border-style: dashed;
	}
	.mul-row .cell.hidden.shown {
		animation: cellPop 0.35s ease;
	}

	/* Stage 3 */
	.down-flow {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.5rem;
	}
	.vec-block {
		display: inline-flex;
		flex-direction: column;
		gap: 0.2rem;
		padding: 0.32rem 0.4rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.72);

		small {
			font-size: 0.6rem;
			color: theme('colors.gray.500');
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		}
		&.out-block {
			border-color: rgba(217, 119, 6, 0.28);
			background: rgba(255, 251, 235, 0.72);
			animation: activePulse 1.5s ease-in-out infinite;
		}
	}
	.down-middle {
		display: flex;
		flex: 1;
		min-width: 17rem;
		flex-direction: column;
		gap: 0.25rem;
	}
	.down-calc {
		justify-content: center;
		text-align: center;
	}
	.down-middle .flow-track {
		flex: none;
		height: 2px;
		overflow: visible;
		color: #6d28d9;
		background: linear-gradient(90deg, rgba(139, 92, 246, 0.35), #8b5cf6, rgba(139, 92, 246, 0.35));
	}

	/* Stage 4 */
	.pipeline {
		display: grid;
		grid-template-columns: minmax(0, 1fr) auto minmax(0, 1.35fr) auto minmax(0, 1.35fr) auto minmax(0, 1fr);
		align-items: stretch;
		justify-content: center;
		gap: 0.22rem;
	}
	.pipe-block {
		display: flex;
		min-width: 0;
		width: 100%;
		flex-direction: column;
		align-items: center;
		gap: 0.22rem;
		padding: 0.3rem 0.24rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.72);
		opacity: 0.72;
		transition: all 0.35s ease;

		&.active {
			opacity: 1;
			transform: translateY(-2px);
			border-color: rgba(124, 58, 237, 0.42);
			box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.1);
		}
		&.branch,
		&.output {
			min-width: 0;
		}
		&.output.active {
			border-color: rgba(217, 119, 6, 0.45);
			box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.12);
		}

		small {
			font-size: 0.56rem;
			color: theme('colors.gray.500');
			white-space: nowrap;
		}
	}
	.pipeline .cells {
		flex-wrap: nowrap;
		justify-content: center;
		gap: 1px;
	}
	.pipeline .cells.small .cell {
		min-width: 0;
		padding: 0.12rem 0.12rem;
		font-size: 0.56rem;
	}
	.pipeline .branch-row > span {
		width: 1.55rem;
		font-size: 0.55rem;
	}
	.pipe-label {
		font-size: 0.62rem;
		font-weight: 700;
		color: theme('colors.gray.600');
		white-space: nowrap;
	}
	.pipe-arrow {
		display: flex;
		align-items: center;
		justify-content: center;
		width: 1.25rem;
		.flow-track {
			min-width: 1.1rem;
		}
	}
	.branch-row {
		display: flex;
		align-items: center;
		gap: 0.25rem;
		width: 100%;
		justify-content: center;

		> span {
			width: 2.1rem;
			font-size: 0.58rem;
			font-weight: 600;
			text-align: right;
			color: theme('colors.gray.500');
			white-space: nowrap;
		}
		&.gate > span {
			color: theme('colors.violet.600');
		}
		&.up > span {
			color: theme('colors.blue.600');
		}
		&.hidden > span {
			color: theme('colors.emerald.600');
		}
	}

	@media (max-width: 720px) {
		.anim-panel {
			padding: 0.5rem;
		}
		.pipeline {
			grid-template-columns: 1fr;
		}
		.pipe-arrow {
			width: 100%;
		}
		.pipeline .cells {
			flex-wrap: wrap;
		}
		.pipeline .cells.small .cell {
			min-width: 2.05rem;
			font-size: 0.6rem;
		}
		.pipeline .branch-row > span {
			width: 2.1rem;
		}
		.mul-row {
			grid-template-columns: 2.2rem minmax(0, 1.2fr) 0.8rem minmax(0, 1fr) 0.8rem minmax(0, 1.1fr);
			gap: 0.2rem;
		}
		.st-row {
			grid-template-columns: 2.8rem 2.9rem 2.9rem 1fr;
		}
	}
</style>
