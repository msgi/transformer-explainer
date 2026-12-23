<script lang="ts">
	export let data: number[][];
	export let rowLabels: string[] = [];
	export let colLabels: string[] = [];
	export let caption = '';
	export let tone: 'neutral' | 'q' | 'k' | 'v' | 'score' | 'weight' | 'concat' = 'neutral';
	export let digits = 2;

	const formatValue = (value: number) => {
		if (!Number.isFinite(value)) return '−∞';
		const rounded = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
		return rounded.toFixed(digits);
	};

	$: finite = data.flat().filter((v) => Number.isFinite(v));
	$: maxAbs = Math.max(0.001, ...finite.map((v) => Math.abs(v)));
	$: maxWeight = Math.max(0.001, ...finite);

	const cellStyle = (value: number) => {
		if (!Number.isFinite(value)) {
			return 'background: rgba(148,163,184,0.14); color: #94a3b8;';
		}
		if (tone === 'weight') {
			const ratio = Math.max(0, Math.min(1, value / maxWeight));
			const alpha = 0.06 + ratio * 0.7;
			return `background: rgba(124,58,237,${alpha.toFixed(3)}); color: ${ratio > 0.58 ? '#fff' : '#3b2a6b'};`;
		}
		if (tone === 'score' || tone === 'neutral') {
			const ratio = Math.min(1, Math.abs(value) / maxAbs);
			return value >= 0
				? `background: rgba(79,70,229,${(0.04 + ratio * 0.1).toFixed(3)});`
				: `background: rgba(239,68,68,${(0.04 + ratio * 0.1).toFixed(3)});`;
		}
		return '';
	};
</script>

<div class="matrix-box {tone}">
	{#if caption}
		<div class="matrix-caption">{caption}</div>
	{/if}
	<table class="matrix">
		{#if colLabels.length}
			<thead>
				<tr>
					<th></th>
					{#each colLabels as col}
						<th>{col}</th>
					{/each}
				</tr>
			</thead>
		{/if}
		<tbody>
			{#each data as row, i}
				<tr>
					{#if rowLabels.length}
						<th class="row-label">{rowLabels[i] ?? ''}</th>
					{/if}
					{#each row as value}
						<td style={cellStyle(value)} class:masked={!Number.isFinite(value)}>
							{formatValue(value)}
						</td>
					{/each}
				</tr>
			{/each}
		</tbody>
	</table>
</div>

<style lang="scss">
	.matrix-box {
		display: inline-flex;
		flex-direction: column;
		gap: 0.25rem;
		padding: 0.4rem 0.45rem 0.45rem;
		border-radius: 0.45rem;
		background: rgba(255, 255, 255, 0.92);
		border: 1px solid theme('colors.gray.200');

		&.q {
			border-color: rgba(59, 130, 246, 0.35);
		}
		&.k {
			border-color: rgba(239, 68, 68, 0.3);
		}
		&.v {
			border-color: rgba(16, 185, 129, 0.32);
		}
		&.score {
			border-color: rgba(99, 102, 241, 0.3);
		}
		&.weight {
			border-color: rgba(124, 58, 237, 0.35);
		}
		&.concat {
			border-color: rgba(245, 158, 11, 0.38);
		}
	}

	.matrix-caption {
		font-size: 0.7rem;
		font-weight: 600;
		color: theme('colors.gray.600');
		text-align: center;
		white-space: nowrap;
	}

	.matrix {
		border-collapse: separate;
		border-spacing: 2px;
		margin: 0 auto;

		th {
			font-size: 0.64rem;
			font-weight: 500;
			color: theme('colors.gray.500');
			padding: 0.08rem 0.16rem;
			white-space: nowrap;
		}

		.row-label {
			text-align: right;
			padding-right: 0.25rem;
			color: theme('colors.gray.600');
		}

		td {
			min-width: 2.35rem;
			padding: 0.2rem 0.26rem;
			border-radius: 0.22rem;
			font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
			font-size: 0.72rem;
			line-height: 1.35;
			text-align: center;
			color: theme('colors.gray.700');
			background: theme('colors.gray.50');
			font-variant-numeric: tabular-nums;
			white-space: nowrap;

			&.masked {
				font-family: inherit;
				font-size: 0.68rem;
			}
		}
	}

	.matrix-box.concat .matrix td {
		min-width: 2.55rem;
	}

	@media (max-width: 720px) {
		.matrix-box {
			transform-origin: top left;
		}
		.matrix td {
			min-width: 2rem;
			font-size: 0.68rem;
			padding: 0.16rem 0.18rem;
		}
	}
</style>
