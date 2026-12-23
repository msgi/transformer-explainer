<script lang="ts">
	import Katex from '~/utils/Katex.svelte';
	import MatrixTable from './MatrixTable.svelte';

	type Params = { W1: number[][]; b1: number[]; W2: number[]; b2: number };
	type Forward = { z1: number[]; h: number[]; z2: number; yhat: number; loss: number };
	type Grads = {
		delta2: number;
		dW2: number[];
		db2: number;
		dh: number[];
		delta1: number[];
		dW1: number[][];
		db1: number[];
	};

	const x = [0.8, -0.4];
	const target = 1;
	const INITIAL: Params = {
		W1: [
			[0.6, -0.5],
			[0.3, 0.8]
		],
		b1: [0.1, -0.1],
		W2: [0.7, -0.6],
		b2: 0.05
	};

	const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

	const forward = (p: Params): Forward => {
		const z1 = p.W1.map((row, i) => row[0] * x[0] + row[1] * x[1] + p.b1[i]);
		const h = z1.map((v) => Math.tanh(v));
		const z2 = p.W2[0] * h[0] + p.W2[1] * h[1] + p.b2;
		const yhat = sigmoid(z2);
		const loss = -(target * Math.log(yhat) + (1 - target) * Math.log(1 - yhat));
		return { z1, h, z2, yhat, loss };
	};

	const backward = (p: Params, fwd: Forward): Grads => {
		const delta2 = fwd.yhat - target;
		const dW2 = fwd.h.map((hv) => delta2 * hv);
		const db2 = delta2;
		const dh = p.W2.map((w) => w * delta2);
		const delta1 = dh.map((d, i) => d * (1 - fwd.h[i] * fwd.h[i]));
		const dW1 = delta1.map((d) => x.map((xv) => d * xv));
		const db1 = [...delta1];
		return { delta2, dW2, db2, dh, delta1, dW1, db1 };
	};

	const applyUpdate = (p: Params, g: Grads, lr: number): Params => ({
		W1: p.W1.map((row, i) => row.map((v, j) => v - lr * g.dW1[i][j])),
		b1: p.b1.map((v, i) => v - lr * g.db1[i]),
		W2: p.W2.map((v, i) => v - lr * g.dW2[i]),
		b2: p.b2 - lr * g.db2
	});

	const STAGES = [
		{ label: '初始化', formula: '\\hat{y} = \\sigma\\!\\left(W_2\\,\\tanh(W_1 x + b_1) + b_2\\right)' },
		{
			label: '前向传播',
			formula: 'z_1 = W_1 x + b_1,\\quad h = \\tanh(z_1),\\quad z_2 = W_2 h + b_2,\\quad \\hat{y} = \\sigma(z_2)'
		},
		{
			label: '计算损失',
			formula: 'L = -\\left[y\\ln\\hat{y} + (1-y)\\ln(1-\\hat{y})\\right]'
		},
		{
			label: '输出层反向',
			formula: '\\delta_2 = \\hat{y} - y,\\quad \\frac{\\partial L}{\\partial W_2} = \\delta_2 h^\\top,\\quad \\frac{\\partial L}{\\partial b_2} = \\delta_2'
		},
		{
			label: '隐藏层反向',
			formula: '\\delta_1 = \\left(W_2^\\top \\delta_2\\right) \\odot (1 - h^2),\\quad \\frac{\\partial L}{\\partial W_1} = \\delta_1 x^\\top,\\quad \\frac{\\partial L}{\\partial b_1} = \\delta_1'
		},
		{
			label: '更新参数',
			formula: '\\theta \\leftarrow \\theta - \\eta\\,\\frac{\\partial L}{\\partial \\theta}'
		}
	];

	let stage = 0;
	let lr = 0.5;

	$: fwd = forward(INITIAL);
	$: grads = backward(INITIAL, fwd);
	$: updated = applyUpdate(INITIAL, grads, lr);
	$: after = forward(updated);
	$: lossDrop = fwd.loss - after.loss;
	$: lossDropPct = (lossDrop / fwd.loss) * 100;

	const fmt = (v: number, digits = 2) => (Math.abs(v) < 0.5 * 10 ** -digits ? 0 : v).toFixed(digits);
	const vec = (arr: number[], digits = 2) => `[${arr.map((v) => fmt(v, digits)).join(', ')}]`;

	const VIEW_W = 580;
	const inNodes = [
		{ x: 74, y: 62, label: 'x₁', val: fmt(x[0]) },
		{ x: 74, y: 132, label: 'x₂', val: fmt(x[1]) }
	];
	$: hidNodes = [
		{ x: 290, y: 62, label: 'h₁', val: stage === 0 ? '待算' : stage >= 5 ? fmt(after.h[0]) : fmt(fwd.h[0]) },
		{ x: 290, y: 132, label: 'h₂', val: stage === 0 ? '待算' : stage >= 5 ? fmt(after.h[1]) : fmt(fwd.h[1]) }
	];
	$: outNode = {
		x: 488,
		y: 97,
		label: 'ŷ',
		val: stage === 0 ? '待算' : stage >= 5 ? fmt(after.yhat) : fmt(fwd.yhat)
	};

	const conn = (x1: number, y1: number, r1: number, x2: number, y2: number, r2: number) => {
		const dx = x2 - x1;
		const dy = y2 - y1;
		const len = Math.hypot(dx, dy) || 1;
		const ux = dx / len;
		const uy = dy / len;
		return {
			x1: x1 + ux * r1,
			y1: y1 + uy * r1,
			x2: x2 - ux * r2,
			y2: y2 - uy * r2
		};
	};

	$: edgeList = [
		...inNodes.flatMap((a) =>
			hidNodes.map((b) => ({ ...conn(a.x, a.y, 20, b.x, b.y, 23), kind: 'ih' as const }))
		),
		...hidNodes.map((a) => ({
			...conn(a.x, a.y, 23, outNode.x, outNode.y, 25),
			kind: 'ho' as const
		}))
	];

	const edgeStroke = (kind: 'ih' | 'ho') => {
		if (stage === 0) return '#cbd5e1';
		if (stage <= 2) return '#60a5fa';
		if (stage === 3) return kind === 'ho' ? '#ef4444' : '#bfdbfe';
		if (stage === 4) return '#ef4444';
		return '#10b981';
	};

	const edgeWidth = (kind: 'ih' | 'ho') => {
		if (stage === 0) return 1.4;
		if (stage <= 2) return 2;
		if (stage === 3) return kind === 'ho' ? 2.8 : 1.4;
		if (stage === 4) return kind === 'ih' ? 2.6 : 2;
		return 2.2;
	};

	const edgeMarker = (kind: 'ih' | 'ho') => {
		if (stage === 0) return 'url(#bp-arrow-gray)';
		if (stage <= 2) return 'url(#bp-arrow-blue)';
		if (stage === 3) return kind === 'ho' ? 'url(#bp-arrow-red)' : 'url(#bp-arrow-blue)';
		if (stage === 4) return 'url(#bp-arrow-red)';
		return 'url(#bp-arrow-green)';
	};
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互实验 · 反向传播与梯度下降</div>
			<h4>一个 2→2→1 小网络：看清训练的一整步</h4>
		</div>
		<div class="dims-badge">输入 2 · 隐藏 2 (tanh) · 输出 1 (sigmoid)</div>
	</div>

	<div class="net-box">
		<svg viewBox={`0 0 ${VIEW_W} 182`} role="img" aria-label="二输入二隐藏一输出的小型神经网络">
			<defs>
				{#each [
					['gray', '#94a3b8'],
					['blue', '#60a5fa'],
					['red', '#ef4444'],
					['green', '#10b981']
				] as [name, color]}
					<marker id={`bp-arrow-${name}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
						<path d="M 0 0 L 10 5 L 0 10 z" fill={color} />
					</marker>
				{/each}
			</defs>

			<text x="74" y="22" text-anchor="middle" font-size="11" font-weight="600" fill="#64748b">输入层</text>
			<text x="290" y="22" text-anchor="middle" font-size="11" font-weight="600" fill="#64748b">隐藏层 · tanh</text>
			<text x="488" y="22" text-anchor="middle" font-size="11" font-weight="600" fill="#64748b">输出层 · sigmoid</text>

			{#each edgeList as e, i}
				<line
					x1={e.x1}
					y1={e.y1}
					x2={e.x2}
					y2={e.y2}
					stroke={edgeStroke(e.kind)}
					stroke-width={edgeWidth(e.kind)}
					marker-end={edgeMarker(e.kind)}
				/>
			{/each}

			{#each inNodes as n}
				<g>
					<circle cx={n.x} cy={n.y} r="20" fill="#eff6ff" stroke="#60a5fa" stroke-width="1.8" />
					<text x={n.x} y={n.y - 3} text-anchor="middle" font-size="10" fill="#3b82f6">{n.label}</text>
					<text x={n.x} y={n.y + 11} text-anchor="middle" font-size="11" font-weight="600" fill="#1e3a8a">{n.val}</text>
				</g>
			{/each}

			{#each hidNodes as n}
				<g>
					<circle
						cx={n.x}
						cy={n.y}
						r="23"
						fill="#f5f3ff"
						stroke={stage === 4 ? '#ef4444' : '#a78bfa'}
						stroke-width="1.8"
					/>
					<text x={n.x} y={n.y - 3} text-anchor="middle" font-size="10" fill="#7c3aed">{n.label}</text>
					<text x={n.x} y={n.y + 11} text-anchor="middle" font-size="11" font-weight="600" fill="#4c1d95">{n.val}</text>
				</g>
			{/each}

			<g>
				<circle
					cx={outNode.x}
					cy={outNode.y}
					r="25"
					fill="#fff7ed"
					stroke={stage === 3 ? '#ef4444' : stage === 5 ? '#10b981' : '#fb923c'}
					stroke-width="1.8"
				/>
				<text x={outNode.x} y={outNode.y - 3} text-anchor="middle" font-size="10" fill="#ea580c">{outNode.label}</text>
				<text x={outNode.x} y={outNode.y + 11} text-anchor="middle" font-size="11" font-weight="600" fill="#9a3412">{outNode.val}</text>
				<text x={outNode.x + 31} y={outNode.y - 2} font-size="10" fill="#94a3b8">目标</text>
				<text x={outNode.x + 31} y={outNode.y + 12} font-size="11" font-weight="600" fill="#475569">y = 1</text>
			</g>

			{#if stage >= 1}
				<text x="290" y="172" text-anchor="middle" font-size="10" fill="#94a3b8">
					{stage === 3 ? '反向传播：从输出层开始计算梯度' : stage === 4 ? '反向传播：误差信号继续传回隐藏层' : stage === 5 ? '参数更新完成，重新前向得到更低的损失' : '前向传播：数据从左向右流动'}
				</text>
			{/if}
		</svg>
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

		{#if stage === 0}
			<div class="value-grid">
				<div class="vec-card">
					<span class="vc-title">输入 x</span>
					<span class="vc-value">{vec(x)}</span>
				</div>
				<div class="vec-card">
					<span class="vc-title">目标 y</span>
					<span class="vc-value">1（正类）</span>
				</div>
				<MatrixTable
					data={INITIAL.W1}
					rowLabels={['h₁', 'h₂']}
					colLabels={['x₁', 'x₂']}
					caption="W₁ (2×2)"
					tone="score"
				/>
				<div class="vec-card">
					<span class="vc-title">b₁</span>
					<span class="vc-value">{vec(INITIAL.b1)}</span>
				</div>
				<MatrixTable data={[INITIAL.W2]} colLabels={['h₁', 'h₂']} caption="W₂ (1×2)" tone="score" />
				<div class="vec-card">
					<span class="vc-title">b₂</span>
					<span class="vc-value">{fmt(INITIAL.b2)}</span>
				</div>
			</div>
			<p class="stage-note" style="margin-top: 0.5rem !important">
				这是一个随机初始化的小网络：2 个输入 → 2 个 tanh 隐藏单元 → 1 个 sigmoid 输出。训练的目标是让预测概率 ŷ 尽量接近目标 y = 1。
			</p>
		{:else if stage === 1}
			<div class="value-grid">
				<div class="vec-card">
					<span class="vc-title">线性输出 z₁ = W₁x + b₁</span>
					<span class="vc-value">{vec(fwd.z1)}</span>
					<span class="vc-sub">未激活的隐藏层输入</span>
				</div>
				<div class="vec-card accent-purple">
					<span class="vc-title">隐藏状态 h = tanh(z₁)</span>
					<span class="vc-value">{vec(fwd.h)}</span>
					<span class="vc-sub">被压缩到 (-1, 1)</span>
				</div>
				<div class="vec-card">
					<span class="vc-title">输出 logit z₂ = W₂h + b₂</span>
					<span class="vc-value">{fmt(fwd.z2)}</span>
					<span class="vc-sub">单个标量</span>
				</div>
				<div class="vec-card accent-orange">
					<span class="vc-title">预测概率 ŷ = σ(z₂)</span>
					<span class="vc-value">{fmt(fwd.yhat)}</span>
					<span class="vc-sub">距离目标 1 还有差距</span>
				</div>
			</div>
		{:else if stage === 2}
			<div class="loss-box">
				<div class="prob-row">
					<span class="prob-label">预测 ŷ = {fmt(fwd.yhat)}</span>
					<div class="prob-track">
						<div class="prob-fill" style={`width:${(fwd.yhat * 100).toFixed(1)}%`}></div>
						<div class="prob-target" style="left: 100%"></div>
					</div>
					<span class="prob-label right">目标 y = 1.00</span>
				</div>
				<div class="loss-badge">
					<span>二元交叉熵损失</span>
					<strong>L = {fmt(fwd.loss, 4)}</strong>
					<small>-ln({fmt(fwd.yhat, 4)}) ≈ {fmt(fwd.loss, 4)}</small>
				</div>
			</div>
			<p class="stage-note">
				因为目标 y = 1，交叉熵简化为 L = -ln(ŷ)。预测概率 0.65 越偏离 1，损失越大；训练就是要通过调整参数 W₁、b₁、W₂、b₂ 让 L 尽量小。
			</p>
		{:else if stage === 3}
			<div class="value-grid">
				<div class="vec-card accent-red">
					<span class="vc-title">输出误差 δ₂ = ŷ - y</span>
					<span class="vc-value">{fmt(grads.delta2, 4)}</span>
					<span class="vc-sub">Sigmoid + 交叉熵的优雅结果</span>
				</div>
				<MatrixTable
					data={[grads.dW2]}
					colLabels={['h₁', 'h₂']}
					caption="∂L/∂W₂ = δ₂ hᵀ (1×2)"
					tone="score"
					digits={4}
				/>
				<div class="vec-card accent-red">
					<span class="vc-title">∂L/∂b₂ = δ₂</span>
					<span class="vc-value">{fmt(grads.db2, 4)}</span>
					<span class="vc-sub">偏置梯度就是误差本身</span>
				</div>
			</div>
			<p class="stage-note">
				预测概率 0.65 低于目标 1，因此 δ₂ 为负。梯度下降更新时 θ ← θ − η·梯度，负梯度会把 W₂ 和 b₂ 往增大 ŷ 的方向推。
			</p>
		{:else if stage === 4}
			<div class="value-grid">
				<div class="vec-card">
					<span class="vc-title">∂L/∂h = W₂ᵀ δ₂</span>
					<span class="vc-value">{vec(grads.dh, 4)}</span>
				</div>
				<div class="vec-card accent-red">
					<span class="vc-title">δ₁ = ∂L/∂h ⊙ (1 − h²)</span>
					<span class="vc-value">{vec(grads.delta1, 4)}</span>
					<span class="vc-sub">乘 tanh 的导数</span>
				</div>
				<MatrixTable
					data={grads.dW1}
					rowLabels={['h₁', 'h₂']}
					colLabels={['x₁', 'x₂']}
					caption="∂L/∂W₁ = δ₁ xᵀ (2×2)"
					tone="score"
					digits={4}
				/>
				<div class="vec-card">
					<span class="vc-title">∂L/∂b₁ = δ₁</span>
					<span class="vc-value">{vec(grads.db1, 4)}</span>
				</div>
			</div>
			<p class="stage-note">
				误差信号先经 W₂ 反向传回隐藏层，再乘上 tanh 的局部导数 (1 − h²)，得到每个隐藏单元应承担的责任 δ₁；最后用 δ₁ 与输入 x 的外积算出 W₁ 的梯度。
			</p>
		{:else if stage === 5}
			<div class="lr-row">
				<span class="toolbar-label">学习率 η</span>
				{#each [0.1, 0.5, 1.0] as rate}
					<button class="rate-tab" class:active={lr === rate} on:click={() => (lr = rate)}>{rate.toFixed(1)}</button>
				{/each}
				<span class="lr-note">选择不同步长，观察一步更新后的效果</span>
			</div>

			<div class="matrix-row">
				<MatrixTable data={INITIAL.W1} rowLabels={['h₁', 'h₂']} colLabels={['x₁', 'x₂']} caption="更新前 W₁" tone="neutral" />
				<span class="op-arrow">→</span>
				<MatrixTable data={updated.W1} rowLabels={['h₁', 'h₂']} colLabels={['x₁', 'x₂']} caption="更新后 W₁′" tone="concat" />
				<MatrixTable data={[INITIAL.W2]} colLabels={['h₁', 'h₂']} caption="更新前 W₂" tone="neutral" />
				<span class="op-arrow">→</span>
				<MatrixTable data={[updated.W2]} colLabels={['h₁', 'h₂']} caption="更新后 W₂′" tone="concat" />
			</div>
			<div class="vec-compare-row">
				<div class="vec-card">
					<span class="vc-title">b₁ : {vec(INITIAL.b1)} → {vec(updated.b1)}</span>
				</div>
				<div class="vec-card">
					<span class="vc-title">b₂ : {fmt(INITIAL.b2)} → {fmt(updated.b2)}</span>
				</div>
			</div>

			<div class="result-row">
				<div class="result-card">
					<span class="rc-label">预测概率 ŷ</span>
					<strong>{fmt(fwd.yhat, 4)} → {fmt(after.yhat, 4)}</strong>
					<small>更接近目标 1</small>
				</div>
				<div class="result-card">
					<span class="rc-label">损失 L</span>
					<strong>{fmt(fwd.loss, 4)} → {fmt(after.loss, 4)}</strong>
					<small>下降 {fmt(lossDrop, 4)}（{fmt(lossDropPct, 1)}%）</small>
				</div>
				<div class="result-card accent-green">
					<span class="rc-label">本步参数更新</span>
					<strong>η = {lr.toFixed(1)}</strong>
					<small>前向 → 损失 → 反向 → 更新</small>
				</div>
			</div>
			<p class="stage-note">
				一次梯度下降后，预测概率从 {fmt(fwd.yhat)} 升到 {fmt(after.yhat)}，损失从 {fmt(fwd.loss)} 降到 {fmt(after.loss)}。真实的大模型就是这个循环重复成千上万次：每次在一小批数据上做前向传播、计算损失、反向传播求梯度，再用优化器（SGD / AdamW）更新数十亿参数。
			</p>
		{/if}
	</div>

	<div class="controls">
		<button class="ctrl-btn" on:click={() => (stage = Math.max(0, stage - 1))} disabled={stage === 0}>上一步</button>
		<button
			class="ctrl-btn primary"
			on:click={() => (stage = Math.min(STAGES.length - 1, stage + 1))}
			disabled={stage === STAGES.length - 1}
		>
			下一步
		</button>
		<button class="ctrl-btn" on:click={() => { stage = 0; lr = 0.5; }}>重置</button>
		<span class="ctrl-hint">前向传播算预测，反向传播算梯度，梯度下降更新参数——这就是训练的一步。</span>
	</div>
	<div class="source-note">数值示例参考 Tom Yeh《AI by Hand · Backpropagation》（MIT License），便于手算的小型网络。</div>
</div>

<style lang="scss">
	.lab-card {
		margin: 1rem 0 1.4rem;
		padding: 1rem 1.1rem 0.9rem;
		border: 1px solid rgba(16, 185, 129, 0.22);
		border-radius: 0.65rem;
		background: linear-gradient(180deg, rgba(236, 253, 245, 0.7), rgba(255, 255, 255, 0.96));
		box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
	}

	.lab-head {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 0.8rem;
		margin-bottom: 0.55rem;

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
		color: theme('colors.emerald.600');
		font-weight: 600;
	}

	.dims-badge {
		flex-shrink: 0;
		padding: 0.25rem 0.55rem;
		border-radius: 999px;
		background: rgba(16, 185, 129, 0.1);
		color: theme('colors.emerald.700');
		font-size: 0.74rem;
		font-weight: 600;
		white-space: nowrap;
	}

	.net-box {
		border-radius: 0.5rem;
		background: rgba(255, 255, 255, 0.82);
		border: 1px solid theme('colors.gray.200');
		padding: 0.3rem 0.4rem 0.15rem;

		svg {
			display: block;
			width: 100%;
			height: auto;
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
		background: rgba(255, 255, 255, 0.72);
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
			color: theme('colors.emerald.600');
		}

		&.active {
			background: rgba(16, 185, 129, 0.1);
			border-color: theme('colors.emerald.400');
			color: theme('colors.emerald.700');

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
		min-height: 12.5rem;
	}

	.stage-formula {
		display: flex;
		justify-content: center;
		overflow-x: auto;
		padding: 0.05rem 0 0.15rem;
		color: theme('colors.gray.800');

		:global(.katex-display) {
			margin: 0.15rem 0;
		}
	}

	.value-grid {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		justify-content: center;
		gap: 0.5rem;
		margin-top: 0.55rem;
	}

	.vec-card {
		display: flex;
		flex-direction: column;
		justify-content: center;
		gap: 0.12rem;
		padding: 0.45rem 0.6rem;
		border-radius: 0.42rem;
		background: theme('colors.gray.50');
		border: 1px solid theme('colors.gray.200');

		.vc-title {
			font-size: 0.68rem;
			color: theme('colors.gray.500');
		}
		.vc-value {
			font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
			font-size: 0.8rem;
			font-weight: 600;
			color: theme('colors.gray.700');
			white-space: nowrap;
		}
		.vc-sub {
			font-size: 0.64rem;
			color: theme('colors.gray.400');
		}

		&.accent-purple {
			background: rgba(124, 58, 237, 0.06);
			border-color: rgba(124, 58, 237, 0.25);
			.vc-value {
				color: theme('colors.purple.700');
			}
		}
		&.accent-orange {
			background: rgba(245, 158, 11, 0.07);
			border-color: rgba(245, 158, 11, 0.3);
			.vc-value {
				color: #b45309;
			}
		}
		&.accent-red {
			background: rgba(239, 68, 68, 0.06);
			border-color: rgba(239, 68, 68, 0.25);
			.vc-value {
				color: #b91c1c;
			}
		}
	}

	.loss-box {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: center;
		gap: 0.9rem;
		margin-top: 0.6rem;
	}

	.prob-row {
		display: flex;
		align-items: center;
		gap: 0.45rem;
		flex: 1;
		min-width: 15rem;
		max-width: 24rem;
	}

	.prob-label {
		font-size: 0.72rem;
		color: theme('colors.gray.500');
		white-space: nowrap;

		&.right {
			color: theme('colors.emerald.700');
			font-weight: 600;
		}
	}

	.prob-track {
		position: relative;
		flex: 1;
		height: 0.5rem;
		border-radius: 999px;
		background: theme('colors.gray.200');
		overflow: hidden;

		.prob-fill {
			height: 100%;
			border-radius: 999px;
			background: linear-gradient(90deg, theme('colors.orange.400'), theme('colors.amber.500'));
		}
		.prob-target {
			position: absolute;
			top: -1px;
			bottom: -1px;
			width: 2px;
			background: theme('colors.emerald.600');
			transform: translateX(-3px);
		}
	}

	.loss-badge {
		display: flex;
		flex-direction: column;
		gap: 0.05rem;
		padding: 0.42rem 0.65rem;
		border-radius: 0.45rem;
		background: rgba(239, 68, 68, 0.06);
		border: 1px solid rgba(239, 68, 68, 0.22);

		span {
			font-size: 0.66rem;
			color: theme('colors.gray.500');
		}
		strong {
			font-size: 1rem;
			color: #b91c1c;
			font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		}
		small {
			font-size: 0.64rem;
			color: theme('colors.gray.400');
		}
	}

	.matrix-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: center;
		gap: 0.5rem;
		margin-top: 0.5rem;
	}

	.op-arrow {
		color: theme('colors.gray.400');
		font-size: 1rem;
		font-weight: 600;
	}

	.vec-compare-row {
		display: flex;
		flex-wrap: wrap;
		justify-content: center;
		gap: 0.5rem;
		margin-top: 0.5rem;
	}

	.lr-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.35rem;
		justify-content: center;
		margin-top: 0.1rem;
	}

	.toolbar-label {
		font-size: 0.72rem;
		color: theme('colors.gray.500');
	}

	.rate-tab {
		padding: 0.18rem 0.6rem;
		border-radius: 0.35rem;
		border: 1px solid theme('colors.gray.300');
		background: #fff;
		color: theme('colors.gray.600');
		font-size: 0.74rem;
		font-weight: 600;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		transition: all 0.15s;

		&:hover {
			border-color: theme('colors.emerald.400');
		}
		&.active {
			background: theme('colors.emerald.600');
			border-color: theme('colors.emerald.600');
			color: #fff;
		}
	}

	.lr-note {
		font-size: 0.68rem;
		color: theme('colors.gray.400');
	}

	.result-row {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.5rem;
		margin-top: 0.6rem;
	}

	.result-card {
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		padding: 0.45rem 0.6rem;
		border-radius: 0.45rem;
		background: theme('colors.gray.50');
		border: 1px solid theme('colors.gray.200');

		.rc-label {
			font-size: 0.68rem;
			color: theme('colors.gray.500');
		}
		strong {
			font-size: 0.86rem;
			color: theme('colors.gray.700');
			font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		}
		small {
			font-size: 0.66rem;
			color: theme('colors.gray.400');
		}

		&.accent-green {
			background: rgba(16, 185, 129, 0.07);
			border-color: rgba(16, 185, 129, 0.28);
			strong {
				color: theme('colors.emerald.700');
			}
		}
	}

	.stage-note {
		margin: 0.55rem 0 0 !important;
		font-size: 0.82rem !important;
		line-height: 1.65 !important;
		color: theme('colors.gray.600') !important;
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
			color: theme('colors.emerald.600');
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
		.result-row {
			grid-template-columns: 1fr;
		}
		.ctrl-hint {
			margin-left: 0;
			width: 100%;
		}
	}
</style>
