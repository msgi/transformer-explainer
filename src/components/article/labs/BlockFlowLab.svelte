<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import Katex from '~/utils/Katex.svelte';

	const STAGES = [
		{
			label: '模块总览',
			formula:
				'a = x + \\mathrm{Attn}(\\mathrm{RMSNorm}(x)), \\qquad y = a + \\mathrm{MLP}(\\mathrm{RMSNorm}(a))'
		},
		{
			label: '注意力子层',
			formula:
				'a = x + W_O\\,\\mathrm{softmax}\\!\\left(\\frac{\\tilde Q \\tilde K^\\top}{\\sqrt{d_k}} + M\\right)\\tilde V'
		},
		{
			label: 'MLP 子层',
			formula:
				'y = a + \\mathrm{SwiGLU}(\\mathrm{RMSNorm}(a)) = a + \\big(\\mathrm{SiLU}(u W_{\\mathrm{gate}}) \\odot (u W_{\\mathrm{up}})\\big) W_{\\mathrm{down}}'
		},
		{
			label: '24 层堆叠',
			formula:
				'h^{(l+1)} = h^{(l)} + \\mathrm{MLP}\\!\\left(\\mathrm{RMSNorm}\\big(h^{(l)} + \\mathrm{Attn}(\\mathrm{RMSNorm}(h^{(l)}))\\big)\\right)'
		}
	];

	const OVERVIEW_NODES = [
		{ name: '输入隐藏状态 x', sub: '每个词元 896 维', kind: 'io' },
		{ name: 'RMSNorm', sub: '归一化', kind: 'norm' },
		{ name: '因果自注意力', sub: 'RoPE + GQA + 掩码', kind: 'attn' },
		{ name: '残差相加', sub: 'x 原样绕过', kind: 'add' },
		{ name: 'RMSNorm', sub: '归一化', kind: 'norm' },
		{ name: 'SwiGLU MLP', sub: '逐词元升维再降维', kind: 'mlp' },
		{ name: '残差相加', sub: '输出 y', kind: 'add' }
	];

	const ATTN_STEPS = [
		{ title: 'RMSNorm(x)', desc: '先稳定每个词元向量的数值尺度', tone: 'norm' },
		{ title: 'Q / K / V 投影', desc: '14 个 Query 头、2 个 KV 头（GQA）', tone: 'proj' },
		{ title: 'RoPE 旋转 + 因果掩码', desc: 'Q、K 按位置旋转；未来位置被屏蔽', tone: 'rope' },
		{ title: '注意力加权汇聚', desc: '每个 Query 对可见 Key 做 softmax 加权', tone: 'attn' },
		{ title: '输出投影 W_O', desc: '多头结果拼接后融合回 896 维', tone: 'proj' },
		{ title: '残差相加 x + Attn', desc: '保留原始信息与梯度通路', tone: 'add' }
	];

	const MLP_STEPS = [
		{ title: 'RMSNorm(a)', desc: '归一化后送入前馈网络', tone: 'norm' },
		{ title: 'gate / up 投影', desc: '896 维 → 4,864 维（两路）', tone: 'proj' },
		{ title: 'SiLU 门控 ⊙', desc: 'SiLU(gate) 与 up 逐元素相乘', tone: 'mlp' },
		{ title: 'down 投影', desc: '4,864 维 → 896 维', tone: 'proj' },
		{ title: '残差相加 a + MLP', desc: '得到当前模块输出', tone: 'add' }
	];

	let stage = 0;
	let frame = 0;
	let timer: ReturnType<typeof setInterval> | undefined;

	onMount(() => {
		timer = setInterval(() => {
			frame += 1;
		}, 1400);
	});

	onDestroy(() => {
		if (timer) clearInterval(timer);
	});

	let prevStage = -1;
	let overviewIdx = 0;
	let attnIdx = 0;
	let attnActive = 0;
	let attnDone = false;
	let mlpIdx = 0;
	let mlpActive = 0;
	let mlpDone = false;
	let layerIdx = 0;

	$: if (stage !== prevStage) {
		prevStage = stage;
		frame = 0;
	}

	$: overviewIdx = frame % OVERVIEW_NODES.length;
	$: attnIdx = frame % (ATTN_STEPS.length + 2);
	$: attnActive = Math.min(attnIdx, ATTN_STEPS.length - 1);
	$: attnDone = attnIdx >= ATTN_STEPS.length;
	$: mlpIdx = frame % (MLP_STEPS.length + 2);
	$: mlpActive = Math.min(mlpIdx, MLP_STEPS.length - 1);
	$: mlpDone = mlpIdx >= MLP_STEPS.length;
	$: layerIdx = frame % 24;
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互实验 · 词元向量进入 Transformer 之后</div>
			<h4>一个 Transformer 模块内部的数据流</h4>
		</div>
		<div class="dims-badge">Qwen2.5：24 层 × 896 维</div>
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
					<span class="anim-subtitle">数据依次穿过注意力与 MLP 两个子层，每个子层都带一条残差旁路</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="flow-chain">
					{#each OVERVIEW_NODES as node, i}
						<div class="flow-node {node.kind}" class:active={i === overviewIdx} class:passed={i < overviewIdx}>
							<span class="node-index">{i + 1}</span>
							<strong>{node.name}</strong>
							<span class="node-sub">{node.sub}</span>
						</div>
						{#if i < OVERVIEW_NODES.length - 1}
							<span class="chain-arrow" class:lit={i < overviewIdx}>→</span>
						{/if}
					{/each}
				</div>
				<div class="residual-note">
					<span class="residual-tag">残差旁路：</span>
					<code>x</code> 不经过注意力和 MLP，直接加到子层输出上；因此每个子层只需学习“在原有表示上做什么修改”。
				</div>
				<div class="insight">
					<strong>先看清两个子层分工：</strong>
					自注意力负责让不同位置的词元交换信息（“这个词该看哪些词”）；MLP 负责对每个词元自己的向量做非线性加工（“把收集到的信息怎么理解”）。
					两者都使用 Pre-Norm：先归一化，再送入子层，最后与输入做残差相加。
				</div>
			</div>
		{:else if stage === 1}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">注意力子层：归一化 → 投影 → RoPE/掩码 → 加权 → 输出 → 残差</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="attn-layout">
					<div class="step-list">
						{#each ATTN_STEPS as s, i}
							<div class="step-row" class:active={i === attnActive} class:done={attnDone || i < attnActive}>
								<span class="step-dot {s.tone}">{i + 1}</span>
								<div>
									<strong>{s.title}</strong>
									<span>{s.desc}</span>
								</div>
							</div>
						{/each}
					</div>
					<div class="side-visual">
						<div class="mini-flow">
							<span class="mini-chip input">x</span>
							<span class="mini-arrow">→</span>
							<span class="mini-chip norm" class:active={attnActive === 0 || attnDone}>RMSNorm</span>
							<span class="mini-arrow">→</span>
							<span class="mini-chip proj" class:active={attnActive === 1 || attnDone}>Q K V</span>
							<span class="mini-arrow">→</span>
							<span class="mini-chip rope" class:active={attnActive === 2 || attnDone}>RoPE + 掩码</span>
							<span class="mini-arrow">→</span>
							<span class="mini-chip attn" class:active={attnActive === 3 || attnDone}>softmax(QKᵀ/√d)V</span>
							<span class="mini-arrow">→</span>
							<span class="mini-chip proj" class:active={attnActive === 4 || attnDone}>W_O</span>
							<span class="mini-arrow">→</span>
							<span class="mini-chip add" class:active={attnActive === 5 || attnDone}>+ x</span>
						</div>
						<div class="bypass-line">
							<span class="bypass-left">x</span>
							<span class="bypass-dash"></span>
							<span class="bypass-right">残差旁路</span>
						</div>
						<div class="readout">
							{#if attnDone}
								注意力子层输出 a = x + Attn(RMSNorm(x))。序列中每个词元都得到一份新的 896 维向量，已经混合了可见上下文的信息。
							{:else if attnActive === 1}
								Q/K/V 由输入分别乘可学习权重得到。GQA 下 14 个 Query 头共享 2 组 KV 头，Q 头维度为 64。
							{:else if attnActive === 2}
								RoPE 按位置旋转 Q 和 K；因果掩码把每个 Query 之后的位置分数设为 −∞，防止偷看未来词元。
							{:else if attnActive === 3}
								每个 Query 对所有可见 Key 的分数做 softmax，再对 V 加权求和；权重之和为 1。
							{:else if attnActive === 4}
								各头输出拼接后经过 W_O，重新融合为 896 维向量，与输入的维度保持一致。
							{:else if attnActive === 5}
								最后把子层输出加回原输入 x，得到 a；这条旁路让信息和梯度都能直接向后/向前传递。
							{:else}
								先从 RMSNorm 开始：对每个词元的 896 维向量分别做均方根归一化，不跨词元混合。
							{/if}
						</div>
					</div>
				</div>
			</div>
		{:else if stage === 2}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">MLP 子层：每个词元独立通过同一个前馈网络</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="attn-layout wide-right">
					<div class="step-list">
						{#each MLP_STEPS as s, i}
							<div class="step-row" class:active={i === mlpActive} class:done={mlpDone || i < mlpActive}>
								<span class="step-dot {s.tone}">{i + 1}</span>
								<div>
									<strong>{s.title}</strong>
									<span>{s.desc}</span>
								</div>
							</div>
						{/each}
					</div>
					<div class="side-visual">
						<div class="token-isolation">
							<div class="tok-bars">
								{#each ['今天', '天气', '很好', '，'] as t, i}
									<div class="tok-card" class:focus={mlpActive === 2 && i === 1 || mlpActive === 1 && i === 1}>
										<span>{t}</span>
										<div class="dim-track"><i style={`width:${38 + i * 13}%`}></i></div>
										<small>896 维</small>
									</div>
								{/each}
							</div>
							<div class="isolate-note">每个位置独立计算，彼此不混合</div>
						</div>
						<div class="mlp-shape">
							<div class="shape-step" class:active={mlpActive <= 0 || mlpDone}>
								<span>896</span><small>输入</small>
							</div>
							<span class="shape-arrow">→</span>
							<div class="shape-step up" class:active={mlpActive === 1 || mlpDone}>
								<span>4864</span><small>gate / up</small>
							</div>
							<span class="shape-arrow">→</span>
							<div class="shape-step accent" class:active={mlpActive === 2 || mlpDone}>
								<span>4864</span><small>SiLU(g) ⊙ u</small>
							</div>
							<span class="shape-arrow">→</span>
							<div class="shape-step" class:active={mlpActive === 3 || mlpDone}>
								<span>896</span><small>down 投影</small>
							</div>
						</div>
						<div class="readout">
							{#if mlpDone}
								得到 y = a + MLP(RMSNorm(a))。这就是一个完整 Transformer 模块的输出，接下来送入下一层。
							{:else if mlpActive === 0}
								先做 RMSNorm，让进入 MLP 的向量数值范围保持稳定。
							{:else if mlpActive === 1}
								W_gate 与 W_up 分别把 896 维升到 4,864 维；两个投影的参数量远大于注意力层。
							{:else if mlpActive === 2}
								SiLU(z) = z·σ(z)，再与 up 分支逐元素相乘，形成门控后的中间表示 h。
							{:else if mlpActive === 3}
								W_down 把 4,864 维压回 896 维，使 MLP 的输出能直接与残差相加。
							{:else if mlpActive === 4}
								将 MLP 输出加回输入 a；SwiGLU 在 Qwen2.5-0.5B 中每层约有 1,307 万个参数。
							{/if}
						</div>
					</div>
				</div>
			</div>
		{:else}
			<div class="anim-panel">
				<div class="anim-head">
					<span class="anim-title"><span class="live-dot"></span>动画演示</span>
					<span class="anim-subtitle">同一个模块结构连续堆叠 24 层，逐层更新每个词元的表示</span>
					<button class="anim-replay" on:click={() => (frame = 0)}>重播</button>
				</div>
				<div class="layer-layout">
					<div class="layer-stack">
						{#each Array(24) as _, i}
							<div class="layer-chip" class:active={i === layerIdx} class:done={i < layerIdx}>
								<span>L{i + 1}</span>
							</div>
						{/each}
					</div>
					<div class="layer-side">
						<div class="layer-readout">
							<span class="layer-count">第 {layerIdx + 1} / 24 层</span>
							<div class="layer-progress"><i style={`width:${((layerIdx + 1) / 24) * 100}%`}></i></div>
							<p>
								{layerIdx < 6
									? '较浅的层更多处理相邻词元与局部搭配（例如短语边界、词序）。'
									: layerIdx < 16
										? '中间层逐步整合句法结构与跨词依赖，注意力头开始分工处理不同类型的关系。'
										: '较深的层形成更抽象、更稳定的语义表示，直接服务于最后的下一词元预测。'}
							</p>
						</div>
						<div class="stack-bottom">
							<span class="bottom-chip norm">最终 RMSNorm</span>
							<span class="bottom-arrow">→</span>
							<span class="bottom-chip head">LM Head → 151,936 logits</span>
						</div>
						<div class="insight small">
							24 层结构完全相同，参数各自独立；每层输入输出都是“每个词元一个 896 维向量”。层数增加不会改变隐藏状态形状，只让表示经过更多次
							“注意力汇聚 + MLP 加工”的迭代。到达第 24 层后，取最后一个位置（或需要预测的位置）的向量送入最终 RMSNorm 和 LM Head。
						</div>
					</div>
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
		<span class="ctrl-hint">四个视角共用同一套结构：总览 → 注意力 → MLP → 24 层堆叠。</span>
	</div>

	<div class="footnote">
		注：为便于观察，框图只画“一个词元向量”的主干路径；实际注意力会同时处理序列中的所有词元，并且每一层都各自维护 Q/K/V 投影与 MLP
		权重。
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
			margin: 0.22rem 0;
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
	.flow-chain {
		display: flex;
		flex-wrap: nowrap;
		align-items: stretch;
		gap: 0.22rem;
	}
	.flow-node {
		flex: 1 1 0;
		min-width: 0;
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		padding: 0.38rem 0.3rem;
		border: 1px solid theme('colors.gray.200');
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.82);
		opacity: 0.55;
		transition: all 0.3s ease;
		.node-index {
			font-size: 0.58rem;
			font-weight: 700;
			color: theme('colors.gray.400');
		}
		strong {
			font-size: 0.67rem;
			color: theme('colors.gray.700');
			line-height: 1.3;
		}
		.node-sub {
			font-size: 0.56rem;
			color: theme('colors.gray.500');
			line-height: 1.35;
		}
		&.passed {
			opacity: 0.92;
			border-color: rgba(124, 58, 237, 0.24);
			background: rgba(245, 243, 255, 0.72);
		}
		&.active {
			opacity: 1;
			transform: translateY(-2px);
			border-color: rgba(124, 58, 237, 0.55);
			box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.12);
			background: #fff;
		}
		&.norm {
			&.active {
				border-color: rgba(16, 185, 129, 0.5);
				box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.12);
			}
		}
		&.attn {
			&.active {
				border-color: rgba(37, 99, 235, 0.5);
				box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
			}
		}
		&.mlp {
			&.active {
				border-color: rgba(217, 119, 6, 0.55);
				box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.12);
			}
		}
		&.add {
			&.active {
				border-color: rgba(124, 58, 237, 0.55);
			}
		}
	}
	.chain-arrow {
		flex: none;
		align-self: center;
		font-size: 0.64rem;
		color: theme('colors.gray.300');
		transition: color 0.25s;
		&.lit {
			color: theme('colors.violet.500');
		}
	}
	.residual-note {
		margin-top: 0.5rem;
		padding: 0.38rem 0.5rem;
		border-radius: 0.38rem;
		background: rgba(255, 255, 255, 0.78);
		border: 1px dashed rgba(124, 58, 237, 0.24);
		font-size: 0.72rem;
		line-height: 1.55;
		color: theme('colors.gray.600');
		.residual-tag {
			font-weight: 700;
			color: theme('colors.violet.700');
		}
		code {
			padding: 0.05rem 0.25rem;
			border-radius: 0.22rem;
			background: rgba(124, 58, 237, 0.08);
			color: theme('colors.violet.700');
			font-size: 0.7rem;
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
		&.small {
			font-size: 0.74rem;
			line-height: 1.6;
			margin-top: 0.45rem;
		}
	}
	.attn-layout {
		display: flex;
		flex-wrap: wrap;
		gap: 0.6rem;
	}
	.step-list {
		flex: 1;
		min-width: 15rem;
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}
	.step-row {
		display: flex;
		align-items: flex-start;
		gap: 0.42rem;
		padding: 0.3rem 0.4rem;
		border: 1px solid rgba(148, 163, 184, 0.18);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.6);
		opacity: 0.5;
		transition: all 0.25s ease;
		div {
			display: flex;
			flex-direction: column;
			gap: 0.02rem;
		}
		strong {
			font-size: 0.72rem;
			color: theme('colors.gray.700');
		}
		span:not(.step-dot) {
			font-size: 0.64rem;
			color: theme('colors.gray.500');
			line-height: 1.45;
		}
		&.done {
			opacity: 0.88;
			border-color: rgba(124, 58, 237, 0.2);
			background: rgba(245, 243, 255, 0.56);
		}
		&.active {
			opacity: 1;
			border-color: rgba(124, 58, 237, 0.45);
			background: #fff;
			box-shadow: 0 0 0 2px rgba(124, 58, 237, 0.1);
		}
	}
	.step-dot {
		flex-shrink: 0;
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 1.12rem;
		height: 1.12rem;
		border-radius: 50%;
		font-size: 0.62rem;
		font-weight: 700;
		color: #fff;
		background: theme('colors.gray.400');
		&.norm {
			background: #059669;
		}
		&.proj {
			background: #2563eb;
		}
		&.rope {
			background: #7c3aed;
		}
		&.attn {
			background: #0891b2;
		}
		&.mlp {
			background: #d97706;
		}
		&.add {
			background: #6d28d9;
		}
	}
	.side-visual {
		flex: 1.3;
		min-width: 18rem;
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	.mini-flow {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.22rem;
		padding: 0.4rem;
		border: 1px solid rgba(124, 58, 237, 0.16);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.76);
	}
	.mini-chip {
		padding: 0.2rem 0.36rem;
		border-radius: 0.32rem;
		border: 1px solid theme('colors.gray.200');
		background: #fff;
		font-size: 0.62rem;
		font-weight: 600;
		color: theme('colors.gray.600');
		opacity: 0.55;
		transition: all 0.25s;
		&.active {
			opacity: 1;
			transform: translateY(-1px);
			border-color: rgba(124, 58, 237, 0.5);
			box-shadow: 0 0 0 2px rgba(124, 58, 237, 0.12);
			color: theme('colors.violet.700');
		}
	}
	.mini-arrow {
		font-size: 0.62rem;
		color: theme('colors.gray.400');
	}
	.bypass-line {
		display: flex;
		align-items: center;
		gap: 0.35rem;
		padding: 0 0.3rem;
		font-size: 0.6rem;
		color: theme('colors.violet.500');
		.bypass-left {
			font-weight: 700;
		}
		.bypass-dash {
			flex: 1;
			height: 0;
			border-top: 1.5px dashed rgba(124, 58, 237, 0.45);
		}
		.bypass-right {
			white-space: nowrap;
		}
	}
	.readout {
		flex: 1;
		display: flex;
		align-items: center;
		min-height: 3.5rem;
		padding: 0.5rem 0.6rem;
		border-radius: 0.4rem;
		border-left: 3px solid theme('colors.violet.400');
		background: rgba(124, 58, 237, 0.055);
		font-size: 0.72rem;
		line-height: 1.6;
		color: theme('colors.gray.600');
	}
	.wide-right {
		.side-visual {
			flex: 1.45;
		}
	}
	.token-isolation {
		padding: 0.4rem;
		border: 1px solid rgba(124, 58, 237, 0.16);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.76);
	}
	.tok-bars {
		display: grid;
		grid-template-columns: repeat(4, minmax(0, 1fr));
		gap: 0.28rem;
	}
	.tok-card {
		display: flex;
		flex-direction: column;
		gap: 0.18rem;
		padding: 0.3rem 0.3rem 0.24rem;
		border: 1px solid theme('colors.gray.200');
		border-radius: 0.34rem;
		background: #fff;
		span {
			font-size: 0.7rem;
			font-weight: 600;
			color: theme('colors.gray.700');
			text-align: center;
		}
		small {
			font-size: 0.56rem;
			color: theme('colors.gray.400');
			text-align: center;
		}
		&.focus {
			border-color: rgba(217, 119, 6, 0.55);
			box-shadow: 0 0 0 2px rgba(217, 119, 6, 0.12);
		}
	}
	.dim-track {
		height: 0.3rem;
		border-radius: 999px;
		background: rgba(148, 163, 184, 0.2);
		overflow: hidden;
		i {
			display: block;
			height: 100%;
			border-radius: 999px;
			background: linear-gradient(90deg, #f59e0b, #f97316);
		}
	}
	.isolate-note {
		margin-top: 0.3rem;
		text-align: center;
		font-size: 0.62rem;
		color: theme('colors.amber.700');
		font-weight: 600;
	}
	.mlp-shape {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.25rem;
		padding: 0.4rem;
		border: 1px solid rgba(217, 119, 6, 0.2);
		border-radius: 0.42rem;
		background: rgba(255, 251, 235, 0.7);
	}
	.shape-step {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.04rem;
		padding: 0.26rem 0.4rem;
		border: 1px solid rgba(217, 119, 6, 0.18);
		border-radius: 0.34rem;
		background: #fff;
		opacity: 0.58;
		transition: all 0.25s;
		span {
			font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
			font-size: 0.76rem;
			font-weight: 700;
			color: theme('colors.gray.700');
		}
		small {
			font-size: 0.58rem;
			color: theme('colors.gray.500');
		}
		&.active {
			opacity: 1;
			border-color: rgba(217, 119, 6, 0.5);
			box-shadow: 0 0 0 2px rgba(217, 119, 6, 0.12);
			transform: translateY(-1px);
		}
		&.up span {
			color: #b45309;
		}
		&.accent span {
			color: #c2410c;
		}
	}
	.shape-arrow {
		font-size: 0.66rem;
		color: theme('colors.amber.600');
	}
	.layer-layout {
		display: flex;
		flex-wrap: wrap;
		gap: 0.65rem;
		align-items: stretch;
	}
	.layer-stack {
		flex: 1;
		min-width: 16rem;
		display: grid;
		grid-template-columns: repeat(4, minmax(0, 1fr));
		grid-template-rows: repeat(6, minmax(0, 1fr));
		gap: 0.32rem;
		align-content: stretch;
	}
	.layer-chip {
		display: flex;
		align-items: center;
		justify-content: center;
		padding: 0.3rem 0.2rem;
		border: 1px solid theme('colors.gray.200');
		border-radius: 0.34rem;
		background: rgba(255, 255, 255, 0.76);
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.68rem;
		font-weight: 600;
		color: theme('colors.gray.400');
		transition: all 0.25s;
		&.done {
			color: theme('colors.violet.500');
			border-color: rgba(124, 58, 237, 0.22);
			background: rgba(245, 243, 255, 0.76);
		}
		&.active {
			color: #fff;
			background: theme('colors.violet.600');
			border-color: theme('colors.violet.600');
			transform: scale(1.06);
			box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.16);
		}
	}
	.layer-side {
		flex: 1.15;
		min-width: 16rem;
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	.layer-readout {
		padding: 0.42rem 0.5rem;
		border: 1px solid rgba(124, 58, 237, 0.18);
		border-radius: 0.42rem;
		background: rgba(255, 255, 255, 0.8);
	}
	.layer-count {
		font-size: 0.72rem;
		font-weight: 700;
		color: theme('colors.violet.700');
	}
	.layer-progress {
		margin: 0.28rem 0 0.32rem;
		height: 0.32rem;
		border-radius: 999px;
		background: rgba(148, 163, 184, 0.2);
		overflow: hidden;
		i {
			display: block;
			height: 100%;
			border-radius: 999px;
			background: linear-gradient(90deg, #a78bfa, #7c3aed);
			transition: width 0.3s ease;
		}
	}
	.layer-readout p {
		margin: 0;
		font-size: 0.7rem;
		line-height: 1.55;
		color: theme('colors.gray.600');
	}
	.stack-bottom {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.3rem;
		padding: 0.38rem 0.45rem;
		border: 1px solid rgba(148, 163, 184, 0.22);
		border-radius: 0.4rem;
		background: rgba(255, 255, 255, 0.72);
	}
	.bottom-chip {
		padding: 0.18rem 0.4rem;
		border-radius: 0.32rem;
		font-size: 0.64rem;
		font-weight: 600;
		&.norm {
			background: rgba(16, 185, 129, 0.1);
			color: theme('colors.emerald.700');
		}
		&.head {
			background: rgba(124, 58, 237, 0.1);
			color: theme('colors.violet.700');
		}
	}
	.bottom-arrow {
		font-size: 0.66rem;
		color: theme('colors.gray.400');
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
	.footnote {
		margin-top: 0.5rem;
		font-size: 0.68rem;
		line-height: 1.55;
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
		.flow-chain {
			flex-wrap: wrap;
		}
		.flow-node {
			flex: 1 1 5.5rem;
		}
		.layer-stack {
			grid-template-columns: repeat(3, minmax(0, 1fr));
			grid-template-rows: repeat(8, minmax(2rem, 1fr));
		}
		.tok-bars {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}
</style>
