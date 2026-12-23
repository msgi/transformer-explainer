<script lang="ts">
	import Katex from '~/utils/Katex.svelte';
	import MatrixTable from './MatrixTable.svelte';
	import AttentionStageAnim from './AttentionStageAnim.svelte';

	type Mat = number[][];
	type Head = {
		name: string;
		tag: string;
		desc: string;
		wq: Mat;
		wk: Mat;
		wv: Mat;
	};

	const TOKENS = ['小猫', '追', '老鼠'];
	const X: Mat = [
		[1.2, 0.2],
		[0.2, 1.1],
		[-0.3, 1.0]
	];
	const HEADS: Head[] = [
		{
			name: 'Head 1',
			tag: '主语聚焦',
			desc: '把更多注意力放在句首主语「小猫」上。',
			wq: [
				[1.5, -1],
				[1, 1.5]
			],
			wk: [
				[-1, 1],
				[-0.5, -0.5]
			],
			wv: [
				[0.5, 0.5],
				[-0.5, 0.8]
			]
		},
		{
			name: 'Head 2',
			tag: '动词聚焦',
			desc: '更关注动作「追」，强化谓词信息。',
			wq: [
				[-1.5, 1.5],
				[1.5, -1.5]
			],
			wk: [
				[1.5, 0],
				[1.5, -1.5]
			],
			wv: [
				[0.5, 0.5],
				[-0.5, 0.8]
			]
		},
		{
			name: 'Head 3',
			tag: '全局综合',
			desc: '把注意力较均匀地分给前文，汇总整体语义。',
			wq: [
				[1, 1.5],
				[-1, -0.5]
			],
			wk: [
				[0.5, -1.5],
				[0.5, -1.5]
			],
			wv: [
				[0.5, 0.5],
				[-0.5, 0.8]
			]
		}
	];

	const STAGES = [
		{
			label: 'QKV 投影',
			formula: 'Q = X W^Q,\\quad K = X W^K,\\quad V = X W^V'
		},
		{
			label: '缩放点积',
			formula: 'S = \\frac{QK^\\top}{\\sqrt{d_k}}'
		},
		{
			label: '因果掩码',
			formula: '\\hat{S}_{ij} = \\begin{cases} S_{ij}, & j \\le i \\\\ -\\infty, & j > i \\end{cases}'
		},
		{
			label: 'Softmax',
			formula: 'A_{ij} = \\frac{e^{\\hat{S}_{ij}}}{\\sum_{l=1}^{3} e^{\\hat{S}_{il}}}'
		},
		{
			label: '加权求和',
			formula: 'O = A V'
		},
		{
			label: '多头拼接',
			formula: '\\mathrm{MultiHead}(X) = \\mathrm{Concat}(O_1, O_2, O_3)'
		}
	];

	const SQRT_DK = Math.sqrt(X[0].length);

	const mm = (a: Mat, b: Mat): Mat =>
		a.map((row) => b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)));

	const transpose = (a: Mat): Mat => a[0].map((_, j) => a.map((row) => row[j]));

	const softmax = (row: number[]): number[] => {
		const finite = row.filter((v) => Number.isFinite(v));
		const max = finite.length ? Math.max(...finite) : 0;
		const exps = row.map((v) => (Number.isFinite(v) ? Math.exp(v - max) : 0));
		const sum = exps.reduce((a, b) => a + b, 0) || 1;
		return exps.map((v) => v / sum);
	};

	const computeHead = (head: Head, useMask: boolean) => {
		const q = mm(X, head.wq);
		const k = mm(X, head.wk);
		const v = mm(X, head.wv);
		const scores = mm(q, transpose(k)).map((row) => row.map((value) => value / SQRT_DK));
		const maskedScores = scores.map((row, i) =>
			row.map((value, j) => (useMask && j > i ? -Infinity : value))
		);
		const attn = maskedScores.map(softmax);
		const out = mm(attn, v);
		return { q, k, v, scores, maskedScores, attn, out };
	};

	const argmax = (row: number[]) => row.reduce((best, v, i, arr) => (v > arr[best] ? i : best), 0);

	let headIdx = 0;
	let stage = 0;
	let causal = true;

	$: head = HEADS[headIdx];
	$: current = computeHead(head, causal);
	$: allHeads = HEADS.map((h) => computeHead(h, causal));
	$: concat = TOKENS.map((_, rowIdx) => allHeads.flatMap((h) => h.out[rowIdx]));
	$: lastAttn = current.attn[2];
	$: topIdx = argmax(lastAttn);
	$: dominantPerHead = allHeads.map((h) => argmax(h.attn[2]));
	$: rowSums = current.attn.map((row) => row.reduce((a, b) => a + b, 0));

	const fmt = (value: number) => (Math.abs(value) < 0.005 ? 0 : value).toFixed(2);
</script>

<div class="lab-card">
	<div class="lab-head">
		<div>
			<div class="lab-kicker">交互实验 · 手算多头注意力</div>
			<h4>3 个词元 × 3 个注意力头：完整计算示例</h4>
		</div>
		<div class="dims-badge">
			<Katex math={'d_{\\mathrm{model}} = 2 \\cdot d_k = 2 \\cdot \\sqrt{d_k} \\approx 1.414'} />
		</div>
	</div>

	<div class="input-strip">
		{#each TOKENS as token, i}
			<div class="token-chip">
				<span class="tok-name">{token}</span>
				<span class="tok-vec">[{X[i].map(fmt).join(', ')}]</span>
			</div>
		{/each}
		<div class="strip-note">输入矩阵 X（3 × 2）：每个词元用 2 维向量表示</div>
	</div>

	<div class="toolbar">
		<div class="head-tabs">
			<span class="toolbar-label">选择注意力头</span>
			{#each HEADS as item, i}
				<button class="head-tab" class:active={headIdx === i} on:click={() => (headIdx = i)}>
					<strong>{item.name}</strong>
					<span>{item.tag}</span>
				</button>
			{/each}
		</div>
		<label class="mask-toggle">
			<input type="checkbox" bind:checked={causal} />
			<span>因果掩码</span>
		</label>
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

		<AttentionStageAnim {stage} {headIdx} {causal} tokens={TOKENS} x={X} {head} {current} {allHeads} />

		{#if stage === 0}
			<div class="matrix-row">
				<MatrixTable data={X} rowLabels={TOKENS} caption="输入 X (3×2)" tone="neutral" />
				<span class="op-arrow">→</span>
				<MatrixTable data={current.q} rowLabels={TOKENS} colLabels={['d1', 'd2']} caption="Q = XWq" tone="q" />
				<MatrixTable data={current.k} rowLabels={TOKENS} colLabels={['d1', 'd2']} caption="K = XWk" tone="k" />
				<MatrixTable data={current.v} rowLabels={TOKENS} colLabels={['d1', 'd2']} caption="V = XWv" tone="v" />
			</div>
			<div class="weight-row">
				<span class="mini-label">当前 {head.name} 的权重（2×2）</span>
				<MatrixTable data={head.wq} caption="Wq" tone="q" />
				<MatrixTable data={head.wk} caption="Wk" tone="k" />
				<MatrixTable data={head.wv} caption="Wv" tone="v" />
			</div>
			<p class="stage-note">同一个输入 X，乘以不同的权重矩阵得到 Q、K、V 三套表示；每个头都有自己独立的权重，因此能学习不同的关注模式。</p>
		{:else if stage === 1}
			<div class="matrix-row">
				<MatrixTable data={current.q} rowLabels={TOKENS} colLabels={['d1', 'd2']} caption="Q (3×2)" tone="q" />
				<MatrixTable data={current.k} rowLabels={TOKENS} colLabels={['d1', 'd2']} caption="K (3×2)" tone="k" />
				<span class="op-arrow">→</span>
				<MatrixTable data={current.scores} rowLabels={TOKENS} colLabels={TOKENS} caption="S = QKᵀ / √d_k" tone="score" />
			</div>
			<p class="stage-note">矩阵 S 的第 i 行第 j 列，表示第 i 个词元的 Query 与第 j 个词元的 Key 有多匹配。除以 √d_k 防止维度增大时点积方差过大、Softmax 过于尖锐。</p>
		{:else if stage === 2}
			<div class="matrix-row">
				<MatrixTable data={current.scores} rowLabels={TOKENS} colLabels={TOKENS} caption="缩放后的分数 S" tone="score" />
				<span class="op-arrow">→</span>
				<MatrixTable
					data={current.maskedScores}
					rowLabels={TOKENS}
					colLabels={TOKENS}
					caption={causal ? '掩码后分数 Ŝ（上三角 −∞）' : '掩码关闭：Ŝ = S'}
					tone="score"
				/>
			</div>
			<p class="stage-note">
				{causal
					? '因果掩码把上三角（未来词元）置为 −∞：第 1 个词元只能看自己，第 2 个词元能看前 2 个，第 3 个词元能看全部 3 个。这样训练时就能并行计算，又不会偷看答案。'
					: '当前关闭了因果掩码：每个词元都能看到后面的词元。双向注意力适合 BERT 这类理解任务，但自回归生成必须开启因果掩码。'}
			</p>
		{:else if stage === 3}
			<div class="matrix-row">
				<MatrixTable data={current.maskedScores} rowLabels={TOKENS} colLabels={TOKENS} caption="掩码后分数 Ŝ" tone="score" />
				<span class="op-arrow">→</span>
				<MatrixTable data={current.attn} rowLabels={TOKENS} colLabels={TOKENS} caption="注意力权重 A = softmax(Ŝ)" tone="weight" />
			</div>
			<div class="sum-row">
				{#each rowSums as sum, i}
					<span class="sum-pill">第 {i + 1} 行之和 = {sum.toFixed(2)}</span>
				{/each}
				<span class="sum-note">每一行都是一组概率分布</span>
			</div>
			<div class="insight">
				<strong>读数：</strong>「{TOKENS[2]}」这一行最关注「{TOKENS[topIdx]}」，权重为
				<strong>{(lastAttn[topIdx] * 100).toFixed(1)}%</strong>；其余权重分配给
				{#each TOKENS as tok, i}
					{#if i !== topIdx}<span class="weight-pill">{tok} {(lastAttn[i] * 100).toFixed(1)}%</span>{/if}
				{/each}。
				{headIdx === 0 ? '这正是 Head 1「主语聚焦」的设计。' : headIdx === 1 ? '这正是 Head 2「动词聚焦」的设计。' : 'Head 3 则把权重较均匀地摊开，汇总全局信息。'}
			</div>
		{:else if stage === 4}
			<div class="matrix-row">
				<MatrixTable data={current.attn} rowLabels={TOKENS} colLabels={TOKENS} caption="注意力权重 A (3×3)" tone="weight" />
				<MatrixTable data={current.v} rowLabels={TOKENS} colLabels={['d1', 'd2']} caption="V (3×2)" tone="v" />
				<span class="op-arrow">→</span>
				<MatrixTable data={current.out} rowLabels={TOKENS} colLabels={['d1', 'd2']} caption="输出 O = AV (3×2)" tone="concat" />
			</div>
			<div class="insight">
				<strong>逐行加权：</strong>「{TOKENS[2]}」的输出 =
				{TOKENS.map((tok, i) => `${lastAttn[i].toFixed(2)} × V(${tok})`).join(' + ')}
				= [{current.out[2].map(fmt).join(', ')}]
			</div>
			<p class="stage-note">注意力权重决定「读取多少」，Value 决定「读取什么」。输出 O 的每一行都融合了前文信息，并且仍然保持 2 维，方便后续拼接。</p>
		{:else if stage === 5}
			<div class="head-cards">
				{#each allHeads as h, hi}
					<button
						class="head-card"
						class:active={hi === headIdx}
						on:click={() => {
							headIdx = hi;
						}}
					>
						<div class="hc-head">
							<strong>{HEADS[hi].name}</strong>
							<span>{HEADS[hi].tag}</span>
						</div>
						<div class="hc-bars">
							{#each TOKENS as tok, ti}
								<div class="hc-bar-row">
									<span class="hc-tok">{tok}</span>
									<span class="hc-track">
										<span class="hc-fill" style={`width:${(h.attn[2][ti] * 100).toFixed(1)}%`}></span>
									</span>
									<span class="hc-val">{h.attn[2][ti].toFixed(2)}</span>
								</div>
							{/each}
						</div>
						<div class="hc-desc">{HEADS[hi].desc}</div>
					</button>
				{/each}
			</div>
			<div class="matrix-row concat-row">
				<MatrixTable
					data={concat}
					rowLabels={TOKENS}
					colLabels={['H1·1', 'H1·2', 'H2·1', 'H2·2', 'H3·1', 'H3·2']}
					caption="多头拼接 Concat(O₁, O₂, O₃)：3 × 6"
					tone="concat"
				/>
				<div class="concat-note">
					<p>每个头输出 3×2，三个头横向拼接成 3×6；真实模型还会再乘一次输出投影矩阵 W<sup>O</sup>，把拼接结果融合回模型维度。</p>
					<p class="concat-insight">
					对「{TOKENS[2]}」而言：Head 1 最关注「{TOKENS[dominantPerHead[0]]}」，Head 2 最关注「{TOKENS[dominantPerHead[1]]}」，Head 3 最关注「{TOKENS[dominantPerHead[2]]}」但权重分布更均衡——同一个词元同时保留多种关系视角。
					</p>
				</div>
			</div>
		{/if}
	</div>

	<div class="controls">
		<button class="ctrl-btn" on:click={() => (stage = Math.max(0, stage - 1))} disabled={stage === 0}>上一步</button>
		<button class="ctrl-btn primary" on:click={() => (stage = Math.min(STAGES.length - 1, stage + 1))} disabled={stage === STAGES.length - 1}>下一步</button>
		<span class="ctrl-hint">点击上方步骤可直接跳转；切换 Head 或因果掩码会实时重算全部矩阵。</span>
	</div>
	<div class="source-note">手算结构参考 Tom Yeh《AI by Hand · Multihead Attention》（MIT License），数值为便于教学的小规模示例。</div>
</div>

<style lang="scss">
	.lab-card {
		margin: 1rem 0 1.4rem;
		padding: 1rem 1.1rem 0.9rem;
		border: 1px solid rgba(59, 130, 246, 0.2);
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
		background: rgba(59, 130, 246, 0.1);
		color: theme('colors.blue.700');
		font-size: 0.74rem;
		font-weight: 600;
		white-space: nowrap;

		:global(.katex) {
			font-size: 1em;
			line-height: 1;
		}
	}

	.input-strip {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.45rem;
		padding: 0.5rem 0.55rem;
		border-radius: 0.45rem;
		background: rgba(255, 255, 255, 0.8);
		border: 1px solid theme('colors.gray.200');
	}

	.token-chip {
		display: inline-flex;
		align-items: center;
		gap: 0.35rem;
		padding: 0.2rem 0.45rem;
		border-radius: 0.35rem;
		background: theme('colors.gray.50');
		border: 1px solid theme('colors.gray.200');

		.tok-name {
			font-size: 0.82rem;
			font-weight: 600;
			color: theme('colors.gray.700');
		}
		.tok-vec {
			font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
			font-size: 0.72rem;
			color: theme('colors.gray.500');
		}
	}

	.strip-note {
		margin-left: auto;
		font-size: 0.7rem;
		color: theme('colors.gray.400');
	}

	.toolbar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: 0.5rem;
		margin-top: 0.65rem;
	}

	.head-tabs {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.35rem;
	}

	.toolbar-label {
		font-size: 0.72rem;
		color: theme('colors.gray.500');
		margin-right: 0.1rem;
	}

	.head-tab {
		display: inline-flex;
		align-items: baseline;
		gap: 0.3rem;
		padding: 0.25rem 0.55rem;
		border-radius: 0.4rem;
		border: 1px solid theme('colors.gray.300');
		background: #fff;
		color: theme('colors.gray.600');
		font-size: 0.76rem;
		transition: all 0.15s;

		span {
			font-size: 0.66rem;
			color: theme('colors.gray.400');
		}

		&:hover {
			border-color: theme('colors.blue.400');
		}

		&.active {
			background: theme('colors.blue.600');
			border-color: theme('colors.blue.600');
			color: #fff;

			span {
				color: rgba(255, 255, 255, 0.82);
			}
		}
	}

	.mask-toggle {
		display: inline-flex;
		align-items: center;
		gap: 0.35rem;
		padding: 0.25rem 0.55rem;
		border-radius: 0.4rem;
		border: 1px solid theme('colors.gray.300');
		background: #fff;
		font-size: 0.76rem;
		color: theme('colors.gray.600');
		cursor: pointer;
		user-select: none;

		input {
			accent-color: theme('colors.purple.600');
			margin: 0;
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
			border-color: theme('colors.blue.300');
			color: theme('colors.blue.600');
		}

		&.active {
			background: rgba(59, 130, 246, 0.1);
			border-color: theme('colors.blue.400');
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
	}

	.sum-note {
		font-size: 0.7rem;
		color: theme('colors.gray.400');
	}

	.insight {
		margin-top: 0.6rem;
		padding: 0.5rem 0.65rem;
		border-radius: 0.4rem;
		border-left: 3px solid theme('colors.purple.400');
		background: rgba(124, 58, 237, 0.055);
		font-size: 0.82rem;
		line-height: 1.65;
		color: theme('colors.gray.600');

		strong {
			color: theme('colors.purple.700');
		}
	}

	.weight-pill {
		display: inline-block;
		margin-left: 0.25rem;
		padding: 0.02rem 0.35rem;
		border-radius: 0.25rem;
		background: rgba(255, 255, 255, 0.8);
		border: 1px solid rgba(124, 58, 237, 0.2);
		font-size: 0.72rem;
		color: theme('colors.gray.600');
		white-space: nowrap;
	}

	.head-cards {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.5rem;
		margin-top: 0.4rem;
	}

	.head-card {
		text-align: left;
		padding: 0.5rem 0.55rem;
		border-radius: 0.45rem;
		border: 1px solid theme('colors.gray.200');
		background: #fff;
		transition: all 0.15s;
		cursor: pointer;

		&:hover {
			border-color: theme('colors.blue.300');
		}
		&.active {
			border-color: theme('colors.blue.500');
			box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.12);
		}

		.hc-head {
			display: flex;
			align-items: baseline;
			gap: 0.3rem;
			margin-bottom: 0.3rem;

			strong {
				font-size: 0.78rem;
				color: theme('colors.gray.700');
			}
			span {
				font-size: 0.66rem;
				color: theme('colors.blue.600');
			}
		}

		.hc-bar-row {
			display: flex;
			align-items: center;
			gap: 0.25rem;
			margin: 0.14rem 0;

			.hc-tok {
				width: 2.1rem;
				font-size: 0.66rem;
				color: theme('colors.gray.500');
				flex-shrink: 0;
			}
			.hc-track {
				flex: 1;
				height: 0.36rem;
				border-radius: 999px;
				background: theme('colors.gray.100');
				overflow: hidden;
			}
			.hc-fill {
				display: block;
				height: 100%;
				border-radius: 999px;
				background: linear-gradient(90deg, theme('colors.blue.400'), theme('colors.purple.500'));
			}
			.hc-val {
				width: 1.9rem;
				text-align: right;
				font-size: 0.64rem;
				font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
				color: theme('colors.gray.500');
				flex-shrink: 0;
			}
		}

		.hc-desc {
			margin-top: 0.3rem;
			font-size: 0.66rem;
			line-height: 1.4;
			color: theme('colors.gray.400');
		}
	}

	.concat-row {
		align-items: flex-start;
		justify-content: center;
		gap: 0.75rem;
	}

	.concat-note {
		flex: 1;
		min-width: 12rem;
		max-width: 22rem;
		font-size: 0.78rem;
		line-height: 1.6;
		color: theme('colors.gray.500');

		p {
			margin: 0 0 0.35rem !important;
			font-size: 0.78rem !important;
			line-height: 1.6 !important;
			color: theme('colors.gray.500') !important;
		}

		.concat-insight {
			padding: 0.4rem 0.5rem;
			border-radius: 0.35rem;
			background: rgba(245, 158, 11, 0.08);
			color: theme('colors.gray.600') !important;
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
		.strip-note {
			margin-left: 0;
			width: 100%;
		}
		.head-cards {
			grid-template-columns: 1fr;
		}
		.ctrl-hint {
			margin-left: 0;
			width: 100%;
		}
	}
</style>
