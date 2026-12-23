import { get } from 'svelte/store';
import {
	expandedBlock,
	weightPopover,
	isBoundingBoxActive,
	textbookCurrentPageId,
	isExpandOrCollapseRunning,
	isFetchingModel,
	userId
} from '~/store';
import {
	highlightElements,
	removeHighlightFromElements,
	applyTransformerBoundingHeight,
	resetElementsHeight,
	highlightAttentionPath,
	removeAttentionPathHighlight,
	removeFingerFromElements
} from '~/utils/textbook';
import { drawResidualLine } from './animation';

export interface TextbookPage {
	id: string;
	title: string;
	content?: string;
	component?: any;
	timeoutId?: number;
	on: () => void;
	out: () => void;
	complete?: () => void;
}

const { drawLine, removeLine } = drawResidualLine();

const modelCompare = (title: string, rows: [string, string][]) => `
<div class="model-compare">
	<div class="mc-title">${title}</div>
	${rows
		.map(
			([model, detail]) =>
				`<div class="mc-row"><span class="mc-model">${model}</span><span>${detail}</span></div>`
		)
		.join('')}
</div>`;

const modelNote = (text: string) => `<p class="model-note">${text}</p>`;

export const textPages: TextbookPage[] = [
	{
		id: 'what-is-transformer',
		title: 'Transformer是什么?',
		content: `<p><strong>Transformer</strong> 是现代人工智能的核心架构，驱动着 ChatGPT、Gemini 等模型。它于 2017 年被提出，彻底改变了 AI 处理信息的方式，既用于海量数据训练，也用于生成输出的推理过程。此处使用的 Qwen2.5-0.5B-Instruct（约 5 亿参数）与主流大模型一脉相承，同时体积较小，适合学习基本原理。</p>
${modelCompare('主流模型组件一览', [
	['GPT-2/3', '学习式绝对位置编码 · LayerNorm · GELU · MHA'],
	['Llama 3', 'RoPE · RMSNorm · SwiGLU · GQA'],
	['Qwen2.5', 'RoPE · RMSNorm · SwiGLU · GQA（本模型）'],
	['DeepSeek-V3', 'RoPE · RMSNorm · SwiGLU-MoE · MLA']
])}`,
		on: () => {},
		out: () => {}
	},
	{
		id: 'how-transformers-work',
		title: 'Transformers是如何工作的?',
		content: `<p>Transformer模型并非魔法——它们通过不断追问：</p> 
		<blockquote class="question"> “给定当前输入，下一个最可能的词是什么？” </blockquote> 来逐步构建文本。
		<p>此处我们将探讨训练好的模型如何生成文本。您可以输入自定义文本或使用示例，然后点击<strong>生成</strong>查看运行效果。若模型尚未就绪，请尝试其他<strong>示例</strong>。</p>`,
		on: () => {
			highlightElements(['.input-form']);
			if (get(isFetchingModel)) {
				highlightElements(['.input-form .select-button']);
			} else {
				highlightElements(['.input-form .generate-button']);
			}
		},
		out: () => {
			removeHighlightFromElements([
				'.input-form',
				'.input-form .select-button',
				'.input-form .generate-button'
			]);
		},
		complete: () => {
			removeFingerFromElements(['.input-form .select-button', '.input-form .generate-button']);
			if (get(textbookCurrentPageId) === 'how-transformers-work') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'how-transformers-work'
				});
			}
		}
	},
	{
		id: 'transformer-architecture',
		title: 'Transformer架构',
		content:
			'<p>Transformer模型包含三个主要部分：</p><div class="numbered-list"><div class="numbered-item"><span class="number-circle">1</span><div class="item-content"><strong>嵌入层</strong>将文本转化为数字表示</div></div><div class="numbered-item"><span class="number-circle">2</span><div class="item-content"><strong>Transformer模块</strong>通过自注意力机制融合信息，并经由MLP进行精细化处理</div></div><div class="numbered-item"><span class="number-circle">3</span><div class="item-content"><strong>概率输出层</strong>预测每个后续标记的生成概率</div></div></div>' +
			modelNote(
				'对照：主流模型都沿用这三大块，差异主要集中在位置编码、注意力头组织、归一化与 MLP 的具体实现，后续各页会逐一对比。'
			),
		on: () => {
			const selectors = [
				'.step.embedding',
				'.step.softmax',
				'.transformer-bounding',
				'.transformer-bounding-title'
			];
			highlightElements(selectors);
			applyTransformerBoundingHeight(['.softmax-bounding', '.embedding-bounding']);
		},
		out: () => {
			const selectors = [
				'.step.embedding',
				'.step.softmax',
				'.transformer-bounding',
				'.transformer-bounding-title'
			];
			removeHighlightFromElements(selectors);
			resetElementsHeight(['.softmax-bounding', '.embedding-bounding']);
		}
	},
	{
		id: 'embedding',
		title: '嵌入',
		content: `<p>在Transformer处理文本之前，它首先会将文本切分成小单元，并将每个单元表示为数字列表（向量）。此过程称为<strong>嵌入</strong>，该术语既可指代处理过程，也可指生成的向量结果。</p><p>在本工具中，每个向量显示为矩形，悬停其上可查看其维度大小。</p>
${modelCompare('主流模型嵌入维度', [
	['GPT-2 Small', '768 维'],
	['Llama 3 8B', '4,096 维'],
	['Qwen2.5-0.5B', '896 维（本模型）'],
	['DeepSeek-V3', '7,168 维']
])}`,
		on: () => {
			highlightElements(['.step.embedding .title']);
		},
		out: () => {
			removeHighlightFromElements(['.step.embedding .title']);
		},
		complete: () => {
			removeFingerFromElements(['.step.embedding .title']);
			if (get(textbookCurrentPageId) === 'embedding') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'embedding'
				});
			}
		}
	},
	{
		id: 'token-embedding',
		title: '词元嵌入',
		content: `<p><strong>分词处理</strong>将输入文本拆分为词元——像单词或词部件的小单元。Qwen2.5 拥有 151,936 个词元的词汇表，每个词元都有唯一 ID。</p><p>在<strong>词元嵌入</strong>步骤中，每个词元都会从一个大型查找表中匹配到由 896 个数字组成的向量。这些向量在训练过程中学习得到，能最优地表示每个词元的语义。</p>
${modelCompare('输入嵌入与输出投影', [
	['GPT-2', '输入嵌入与输出投影共享（weight tying）'],
	['Qwen2.5-0.5B', '同样共享（本模型）'],
	['Llama 3', '输入嵌入与 LM Head 使用独立矩阵'],
	['DeepSeek-V3', '输入嵌入与 LM Head 使用独立矩阵']
])}`,
		on: function () {
			const selectors = [
				'.token-column .column.token-string',
				'.token-column .column.token-embedding'
			];
			if (get(expandedBlock).id !== 'embedding') {
				expandedBlock.set({ id: 'embedding' });
				this.timeoutId = setTimeout(() => {
					highlightElements(selectors);
				}, 500);
			} else {
				highlightElements(selectors);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			const selectors = [
				'.token-column .column.token-string',
				'.token-column .column.token-embedding'
			];
			removeHighlightFromElements(selectors);
			if (get(textbookCurrentPageId) !== 'positional-encoding') expandedBlock.set({ id: null });
		}
	},
	{
		id: 'positional-encoding',
		title: '位置编码',
		content: `<p>词序在语言中至关重要。<strong>位置编码</strong>为每个词元提供其在序列中位置的信息。</p><p>Qwen2.5 使用旋转位置编码（RoPE）：在注意力层中根据词元位置对 Query 和 Key 向量施加旋转，从而编码顺序关系，而不是把位置向量直接加到词嵌入上。</p>
${modelCompare('主流位置编码方案', [
	['GPT-2/3', '学习式绝对位置编码，将位置向量与词嵌入相加'],
	['Llama 3', 'RoPE：根据位置旋转 Query / Key'],
	['Qwen2.5', 'RoPE，θ = 1,000,000（本模型）'],
	['DeepSeek-V3', 'RoPE，作用于 MLA 中解耦的旋转部分']
])}`,
		on: function () {
			const selectors = ['.embedding .rope-note'];
			if (get(expandedBlock).id !== 'embedding') {
				expandedBlock.set({ id: 'embedding' });
				this.timeoutId = setTimeout(() => {
					highlightElements(selectors);
				}, 500);
			} else {
				highlightElements(selectors);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			const selectors = ['.embedding .rope-note'];
			removeHighlightFromElements(selectors);
			if (get(textbookCurrentPageId) !== 'token-embedding') expandedBlock.set({ id: null });
		}
	},
	{
		id: 'blocks',
		title: '重复堆叠的Transformer模块',
		content: `<p><strong>Transformer模块</strong>是模型中的核心处理单元，包含两个组成部分：</p><ul><li><strong>多头自注意力</strong>——实现词元间的信息交互</li><li><strong>多层感知机（MLP）</strong>——逐词元精细化处理特征</li></ul><p>通过堆叠多个模块，词元表征会逐层丰富。Qwen2.5-0.5B-Instruct 共包含 24 个此类模块。</p>
${modelCompare('主流模型层数对比', [
	['GPT-2/3', 'GPT-2 Small 12 层；GPT-3 96 层'],
	['Llama 3', '8B 32 层；70B 80 层'],
	['Qwen2.5-0.5B', '24 层（本模型）'],
	['DeepSeek-V3', '61 层（前 3 层稠密，其余为 MoE）']
])}`,
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements([
						'.transformer-bounding',
						'.step.transformer-blocks .guide',
						'.attention > .title',
						'.mlp > .title'
					]);
					highlightElements(['.transformer-bounding-title'], 'textbook-button-highlight');
					isBoundingBoxActive.set(true);
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements([
				'.transformer-bounding',
				'.step.transformer-blocks .guide',
				'.attention > .title',
				'.mlp > .title'
			]);
			removeHighlightFromElements(['.transformer-bounding-title'], 'textbook-button-highlight');
			isBoundingBoxActive.set(false);
		},
		complete: () => {
			removeFingerFromElements(['.transformer-bounding-title']);
			if (get(textbookCurrentPageId) === 'blocks') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'blocks'
				});
			}
		}
	},
	{
		id: 'self-attention',
		title: '多头自注意力机制',
		content:
			'<p><strong>自注意力机制</strong>使模型能够自主判断输入中哪些部分与每个词元最相关。这有助于模型捕捉语义关联和词间关系，即使相距较远的词汇也能建立连接。</p><p>在<strong>多头注意力</strong>架构中，模型并行执行多个注意力计算过程，每个过程专注于文本中不同的关联模式。</p>' +
			modelNote(
				'对照：主流模型的差异主要在 Q/K/V 头的共享方式——MHA、GQA、MQA 与 MLA，下一节会具体展开。'
			),
		on: () => {
			highlightElements(['.step.attention']);
		},
		out: () => {
			removeHighlightFromElements(['.step.attention']);
		}
	},
	{
		id: 'qkv',
		title: 'Query, Key, Value',
		content: `
		<p>自注意力会把每个词元的嵌入转换成 <span class="highlight">三个向量</span>—— <span class="blue">Query</span>、 <span class="red">Key</span> 与 <span class="green">Value</span>，转换通过可训练的权重完成。</p><p>生成之后，<span class="blue">Query</span> 与 <span class="red">Key</span> 的比较结果给出关联度，该关联度再作为 <span class="green">Value</span> 的加权系数。</p>
${modelCompare('QKV 投影方式对比', [
	['GPT-2/3', '标准 MHA：每个头独立投影 Q、K、V'],
	['Llama 3', '标准 Q/K/V 线性投影，再按头切分'],
	['Qwen2.5', '标准 Q/K/V 投影 + GQA（本模型）'],
	['DeepSeek-V3', 'MLA：KV 先压缩为低秩潜向量，再生成 K/V']
])}
`,
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements(['g.path-group.qkv', '.step.qkv .qkv-column']);
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements(['g.path-group.qkv', '.step.qkv .qkv-column']);
			weightPopover.set(null);
		},
		complete: () => {
			removeFingerFromElements(['.step.qkv .qkv-column']);
			if (get(textbookCurrentPageId) === 'qkv') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'qkv'
				});
			}
		}
	},

	{
		id: 'multi-head',
		title: '多头',
		content: `<p>模型会把 Q/K/V 分成多个<strong>注意力头</strong>，每个头专注于语法结构、语义关联或长程依赖等不同模式。Qwen2.5-0.5B-Instruct 有 14 个 Query 头，并采用 <strong>GQA</strong>：2 组 Key/Value 头由全部 Query 头共享，每组 7 个 Query 头。</p>
${modelCompare('主流注意力头配置', [
	['GPT-2/3', 'MHA：每个 Query 头都有独立的 K/V 头'],
	['Falcon', 'MQA：所有 Query 头共享 1 组 K/V'],
	['Llama 3', 'GQA：8B 为 32 Q / 8 KV；70B 为 64 Q / 8 KV'],
	['Qwen2.5-0.5B', 'GQA：14 Q / 2 KV，每组 7 个 Q 头（本模型）'],
	['DeepSeek-V3', 'MLA：KV 压缩为低秩潜向量，显著降低 KV Cache']
])}`,
		on: () => {
			highlightAttentionPath();
			highlightElements(['.multi-head .head-title']);
		},
		out: () => {
			removeAttentionPathHighlight();
			removeHighlightFromElements(['.multi-head .head-title']);
		},
		complete: () => {
			removeFingerFromElements(['.multi-head .head-title']);
			if (get(textbookCurrentPageId) === 'multi-head') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'multi-head'
				});
			}
		}
	},
	{
		id: 'masked-self-attention',
		title: '掩码自注意力',
		content: `<p>在每个注意力头中，模型会确定每个词元对其他词元的关注程度：</p><ul><li><strong>点积计算</strong>——将<span class="blue">Query</span>与<span class="red">Key</span>的对应数值相乘，求和后得到<span class="purple">注意力分数</span>。</li><li><strong>掩码处理</strong>——遮蔽后续词元以确保模型无法窥见未来信息。</li><li><strong>Softmax转换</strong>——将分数转换为概率值，每行之和为1，清晰显示对前文词元的关注分布。</li></ul>
${modelNote(
	'对照：GPT-2/3、Llama 3、Qwen2.5 使用标准因果掩码；Mistral 7B 叠加滑动窗口，Gemma 2 交替使用局部窗口与全局注意力。'
)}`,
		on: () => {
			highlightAttentionPath();
			highlightElements(['.attention-matrix.attention-result']);
		},
		out: () => {
			removeAttentionPathHighlight();
			removeHighlightFromElements(['.attention-matrix.attention-result']);
			expandedBlock.set({ id: null });
		},
		complete: () => {
			removeFingerFromElements(['.attention-matrix.attention-result']);
			if (get(textbookCurrentPageId) === 'masked-self-attention') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'masked-self-attention'
				});
			}
		}
	},
	{
		id: 'output-concatenation',
		title: '注意力输出 & 拼接',
		content:
			'<p>每个注意力头<span class="highlight">将其<span class="purple">注意力分数</span>与<span class="green">Value</span>相乘，生成注意力输出</span>——这是每个词元在考虑上下文信息后的精炼表征。</p><p>Qwen2.5 会生成 14 个此类输出（每个头 64 维），这些输出将被拼接成一个保持原始维度（896 个数值）的单一向量，再经过线性投影融合。</p>' +
			modelNote(
				'对照：GPT-3 175B 为 96 头 × 128 维，Llama 3 8B 为 32 头 × 128 维，Qwen2.5-0.5B 为 14 头 × 64 维；DeepSeek-V3 用 MLA 压缩 KV，从而减小 KV Cache。'
			),
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements(['path.to-attention-out.value-to-out', '.attention .column.out']);
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements(['path.to-attention-out.value-to-out', '.attention .column.out']);
			weightPopover.set(null);
		},
		complete: () => {
			removeFingerFromElements(['.attention .column.out']);
			if (get(textbookCurrentPageId) === 'output-concatenation') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'output-concatenation'
				});
			}
		}
	},
	{
		id: 'mlp',
		title: 'MLP (多层感知机)',
		content: `<p><strong>多层感知机（MLP）</strong>对注意力输出逐词元做非线性变换，增强特征表达能力。Qwen2.5 采用 <strong>SwiGLU</strong>：通过 gate、up、down 三次线性投影，把 896 维扩展到 4,864 维，经 SiLU 门控后再投影回 896 维。</p>
${modelCompare('主流 MLP / FFN 对比', [
	['GPT-2/3', 'GELU 激活，隐藏层约为嵌入的 4 倍'],
	['Llama 3 / Mistral', 'SwiGLU 门控激活，三个线性投影'],
	['Qwen2.5-0.5B', 'SwiGLU：896 → 4,864 → 896（本模型）'],
	['Gemma 2', 'GeGLU：使用 GELU 的门控变体'],
	['DeepSeek-V3', 'SwiGLU 专家 + MoE 路由（总参数 671B，激活约 37B/token）']
])}`,
		on: () => {
			highlightElements(['.step.mlp', '.operation-col.activation']);
		},
		out: () => {
			removeHighlightFromElements(['.step.mlp', '.operation-col.activation']);
		}
	},

	{
		id: 'output-logit',
		title: '输出逻辑值',
		content: `<p>在所有Transformer模块处理完毕后，最后一个词元的输出嵌入——此时已融合了前文所有词元的上下文信息——将在最终层与习得的权重矩阵相乘。</p> <p>这一操作将生成<strong>逻辑值</strong>，即 151,936 个数值（对应 Qwen2.5 词汇表中的每个词元），这些数值表征着每个词元作为后续词出现的可能性程度。</p>
${modelCompare('主流模型词表 / 逻辑值数量', [
	['GPT-2/3', '50,257 个 logits'],
	['Llama 3', '128,256 个 logits'],
	['Qwen2.5', '151,936 个 logits（本模型）'],
	['DeepSeek-V3', '129,280 个 logits']
])}`,
		on: () => {
			highlightElements(['g.path-group.softmax', '.column.final']);
		},
		out: () => {
			removeHighlightFromElements(['g.path-group.softmax', '.column.final']);
			weightPopover.set(null);
		},
		complete: () => {
			removeFingerFromElements(['.column.final']);
			if (get(textbookCurrentPageId) === 'output-logit') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'output-logit'
				});
			}
		}
	},
	{
		id: 'output-probabilities',
		title: '概率值',
		content:
			'<p>逻辑值仅是原始分数。为使其更易解读，我们将其转换为0到1之间的<strong>概率值</strong>，所有概率之和为1。这能明确展示每个词元作为下一个词出现的可能性。</p><p>我们无需始终选择最高概率的词元，而可采用不同的选择策略，以平衡生成文本的准确性与创造性。</p>',
		on: () => {
			highlightElements(['.step.softmax .title']);
		},
		out: () => {
			removeHighlightFromElements(['.step.softmax .title']);
		},
		complete: () => {
			removeFingerFromElements(['.step.softmax .title']);
			if (get(textbookCurrentPageId) === 'output-probabilities') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'output-probabilities'
				});
			}
		}
	},
	{
		id: 'temperature',
		title: '温度参数',
		content:
			'<p><strong>温度参数</strong>通过在逻辑值转换为概率前对其进行缩放来发挥作用。<strong>较低温度</strong>（如0.2）会放大逻辑值的差异：使较大值更大、较小值更小，从而强化最高分词元的优势，导向更<strong>可预测的选择</strong>；<strong>较高温度</strong>（如1.0及以上）则会缩小差异分布，使低概率词元获得更多竞争机会，从而产生更<strong>富有创意的输出</strong>。</p>',
		on: function () {
			if (get(expandedBlock).id !== 'softmax') {
				expandedBlock.set({ id: 'softmax' });
				this.timeoutId = setTimeout(() => {
					highlightElements([
						'.formula-step.scaled',
						'.title-box.scaled',
						'.content-box.scaled',
						'.temperature-input'
					]);
				}, 500);
			} else {
				highlightElements([
					'.formula-step.scaled',
					'.title-box.scaled',
					'.content-box.scaled',
					'.temperature-input'
				]);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements([
				'.formula-step.scaled',
				'.title-box.scaled',
				'.temperature-input',
				'.content-box.scaled'
			]);
			if (!['temperature', 'sampling'].includes(get(textbookCurrentPageId)))
				expandedBlock.set({ id: null });
		},
		complete: () => {
			removeFingerFromElements(['.temperature-input']);
			if (get(textbookCurrentPageId) === 'temperature') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'temperature'
				});
			}
		}
	},
	{
		id: 'sampling',
		title: '采样策略',
		content:
			'<p>最后，我们需要一种策略来选择下一个词元。虽然存在多种方法，但以下是常见策略：贪心搜索直接选取最高概率词元；<strong>Top-k采样</strong>仅保留概率最高的k个词元；<strong>Top-p采样</strong>则保留总概率至少为p的最小词元集合——通过提前剔除低概率候选来实现筛选。</p><p>随后通过softmax将剩余逻辑值转换为概率分布，并从允许的候选集合中随机选取一个词元。</p>',
		on: function () {
			if (get(expandedBlock).id !== 'softmax') {
				expandedBlock.set({ id: 'softmax' });
				this.timeoutId = setTimeout(() => {
					highlightElements([
						'.formula-step.sampling',
						'.title-box.sampling',
						'.sampling-input',
						'.content-box.sampling'
					]);
				}, 500);
			} else {
				highlightElements([
					'.formula-step.sampling',
					'.title-box.sampling',
					'.sampling-input',
					'.content-box.sampling'
				]);
			}
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements([
				'.formula-step.sampling',
				'.title-box.sampling',
				'.sampling-input',
				'.content-box.sampling'
			]);
			if (!['temperature', 'sampling'].includes(get(textbookCurrentPageId)))
				expandedBlock.set({ id: null });
		},
		complete: () => {
			removeFingerFromElements(['.sampling-input']);
			if (get(textbookCurrentPageId) === 'sampling') {
				window.dataLayer?.push({
					user_id: get(userId),
					event: `textbook-complete`,
					page_id: 'sampling'
				});
			}
		}
	},
	{
		id: 'residual',
		title: '残差连接',
		content: `<p><strong>残差连接</strong>将层的输入与其输出相加，防止信息和学习信号在多层传递过程中衰减。Qwen2.5 的每个模块会两次使用该技术，以训练更深的网络堆叠。</p>
${modelCompare('主流模型残差与归一化布局', [
	['GPT-2/3', 'Pre-Norm：子层前做 LayerNorm，再把子层输出加回输入'],
	['Llama 3 / Qwen2.5', 'Pre-Norm + RMSNorm（本模型同样采用）'],
	['Gemma 2', '子层前后各做一次 RMSNorm（Pre + Post Norm）']
])}`,
		on: function () {
			this.timeoutId = setTimeout(
				() => {
					highlightElements(['.operation-col.residual', '.residual-start']);
					drawLine();
				},
				get(isExpandOrCollapseRunning) ? 500 : 0
			);
		},
		out: function () {
			if (this.timeoutId) {
				clearTimeout(this.timeoutId);
				this.timeoutId = undefined;
			}
			removeHighlightFromElements(['.operation-col.residual', '.residual-start']);
			removeLine();
		}
	},
	{
		id: 'layer-normalization',
		title: 'RMSNorm',
		content: `<p><strong>RMSNorm</strong> 是层归一化的一种变体，它按向量的均方根进行缩放而不减去均值，从而稳定训练与推理过程并提升效率。在 Qwen2.5 中，每个模块会在注意力层前和 MLP 前各执行一次 RMSNorm，并在最终输出层前额外执行一次。</p>
${modelCompare('主流归一化方案', [
	['GPT-2/3', 'LayerNorm：减均值、除以标准差，再做缩放与偏移'],
	['Llama 3 / Qwen2.5', 'RMSNorm：不减均值，仅按均方根缩放（本模型用 RMSNorm）'],
	['Mistral / DeepSeek-V3', 'RMSNorm（通常不带偏置）'],
	['Gemma 2', 'RMSNorm，并在子层前后各执行一次']
])}`,
		on: () => {
			highlightElements(['.operation-col.ln']);
		},
		out: () => {
			removeHighlightFromElements(['.operation-col.ln']);
		}
	},
	{
		id: 'dropout',
		title: 'Dropout',
		content: `<p>在训练过程中，<strong>Dropout</strong>会随机断开部分数值间的连接，以防止模型对特定模式产生过拟合。Qwen2.5 在训练和推理中都将 Dropout 设为 0（可视化中保留该步骤用于对应经典 Transformer 结构），推理阶段同样不会启用 Dropout。</p>
${modelCompare('主流模型 Dropout 配置', [
	['原始论文', '2017 Transformer：Dropout = 0.1'],
	['GPT-2/3', 'Dropout = 0.1'],
	['Llama 3', 'Dropout = 0'],
	['Qwen2.5', 'Dropout = 0（本模型）'],
	['Mistral / DeepSeek-V3', 'Dropout = 0']
])}`,
		on: () => {
			highlightElements(['.operation-col.dropout']);
		},
		out: () => {
			removeHighlightFromElements(['.operation-col.dropout']);
		}
	}
	// {
	// 	id: 'final',
	// 	title: `Let's explore!`,
	// 	content: '',
	// 	on: () => {},
	// 	out: () => {}
	// }
];
