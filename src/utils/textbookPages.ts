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

export const textPages: TextbookPage[] = [
	{
		id: 'what-is-transformer',
		title: 'Transformer是什么?',
		content: `<p><strong>Transformer</strong>是现代人工智能的核心架构，驱动着ChatGPT和Gemini等模型。它于2017年被提出，彻底改变了AI处理信息的方式。该架构既用于海量数据集的训练，也用于生成输出的推理过程。此处我们使用的GPT-2（小规模版本）虽比新型模型简单，但非常适合学习基本原理。</p>
`,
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
			'<p>Transformer模型包含三个主要部分：</p><div class="numbered-list"><div class="numbered-item"><span class="number-circle">1</span><div class="item-content"><strong>嵌入层</strong>将文本转化为数字表示</div></div><div class="numbered-item"><span class="number-circle">2</span><div class="item-content"><strong>Transformer模块</strong>通过自注意力机制融合信息，并经由MLP进行精细化处理</div></div><div class="numbered-item"><span class="number-circle">3</span><div class="item-content"><strong>概率输出层</strong>预测每个后续标记的生成概率</div></div></div>',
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
		content: `<p>在Transformer处理文本之前，它首先会将文本切分成小单元，并将每个单元表示为数字列表（向量）。此过程称为<strong>嵌入</strong>，该术语既可指代处理过程，也可指生成的向量结果。</p><p>在本工具中，每个向量显示为矩形，悬停其上可查看其维度大小。</p>`,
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
		content: `<p><strong>分词处理</strong>将输入文本拆分为词元——像单词或词部件的小单元。GPT-2（小规模版本）拥有50,257个词元的词汇表，每个词元都有唯一ID。</p><p>在<strong>词元嵌入</strong>步骤中，每个词元都会从一个大型查找表中匹配到由768个数字组成的向量。这些向量在训练过程中学习得到，能最优地表示每个词元的语义。</p>`,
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
		content: `<p>词序在语言中至关重要。<strong>位置编码</strong>为每个词元提供其在序列中位置的信息。</p><p>GPT-2通过将学习得到的位置嵌入与词元嵌入相加来实现这一点，但较新的模型可能采用其他方法，例如RoPE（旋转位置编码），该方法通过旋转特定向量来编码位置信息。所有这些方法都旨在帮助模型理解文本中的顺序关系。</p>`,
		on: function () {
			const selectors = [
				'.token-column .column.position-embedding',
				'.token-column .column.symbol'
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
				'.token-column .column.position-embedding',
				'.token-column .column.symbol'
			];
			removeHighlightFromElements(selectors);
			if (get(textbookCurrentPageId) !== 'token-embedding') expandedBlock.set({ id: null });
		}
	},
	{
		id: 'blocks',
		title: '重复堆叠的Transformer模块',
		content: `<p><strong>Transformer模块</strong>是模型中的核心处理单元，包含两个组成部分：</p><ul><li><strong>多头自注意力</strong>——实现词元间的信息交互</li><li><strong>多层感知机（MLP）</strong>——精细化处理每个词元的特征</li></ul><p>模型通过堆叠多个此类模块，使词元表征在传递过程中不断丰富。GPT-2（小规模版本）共包含12个此类模块。</p>`,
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
			'<p><strong>自注意力机制</strong>使模型能够自主判断输入中哪些部分与每个词元最相关。这有助于模型捕捉语义关联和词间关系，即使相距较远的词汇也能建立连接。</p><p>在<strong>多头注意力</strong>架构中，模型并行执行多个注意力计算过程，每个过程专注于文本中不同的关联模式。</p>',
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
	<p>为了实现自注意力机制，每个词元的嵌入会被转换成 <span class="highlight">三个新的嵌入向量</span>—— <span class="blue">Query</span>、 <span class="red">Key</span>与 <span class="green">Value</span>。 该转换过程通过对每个词元嵌入应用不同的权重和偏置来完成。这些参数（权重和偏置）通过训练过程进行优化。</p><p>生成之后，<span class="blue">Query</span>会与<span class="red">Key</span>进行比较以计算关联度，该关联度随后被用作<span class="green">Value</span>的加权系数。</p>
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
		content:
			'<p>在生成<span class="blue">Query</span>、<span class="red">Key</span>与<span class="green">Value</span>后，模型会将它们分割成多个<strong>注意力头</strong>（GPT-2小规模版本为12个）。每个头使用自身独立的<span class="blue">Q</span>/<span class="red">K</span>/<span class="green">V</span>子集，专注于文本中的不同模式——如语法结构、语义关联或长程依赖关系。</p><p>多头机制使模型能够并行学习多种关联模式，从而获得更丰富的语义理解能力。</p>',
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
		content: `<p>在每个注意力头中，模型会确定每个词元对其他词元的关注程度：</p><ul><li><strong>点积计算</strong>——将<span class="blue">Query</span>与<span class="red">Key</span>的对应数值相乘，求和后得到<span class="purple">注意力分数</span>。</li><li><strong>掩码处理</strong>——遮蔽后续词元以确保模型无法窥见未来信息。</li><li><strong>Softmax转换</strong>——将分数转换为概率值，每行之和为1，清晰显示对前文词元的关注分布。</li></ul>`,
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
			'<p>每个注意力头<span class="highlight">将其<span class="purple">注意力分数</span>与<span class="green">Value</span>相乘，生成注意力输出</span>——这是每个词元在考虑上下文信息后的精炼表征。</p><p>GPT-2（小规模版本）会生成12个此类输出，这些输出将被拼接成一个保持原始维度（768个数值）的单一向量。</p>',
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
		content:
			'<p>注意力输出会经过<strong>多层感知机（MLP）</strong>进行精细化处理，以优化词元表征。线性层通过习得的权重和偏置来调整嵌入的数值与维度，随后非线性激活函数决定每个数值的通过程度。</p><p>存在多种激活函数类型；GPT-2采用<strong>GELU</strong>激活函数，该函数允许较小数值部分通过，较大数值完全通过，有助于同时捕捉细微特征与显著模式。</p>',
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
		content: `<p>在所有Transformer模块处理完毕后，最后一个词元的输出嵌入——此时已融合了前文所有词元的上下文信息——将在最终层与习得的权重矩阵相乘。</p> <p>这一操作将生成<strong>逻辑值</strong>，即50,257个数值（对应GPT-2词汇表中的每个词元），这些数值表征着每个词元作为后续词出现的可能性程度。</p>`,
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
		content: `<p>Transformer模型包含若干能提升性能的附加特性，这些特性虽非理解基础原理的核心要素，却至关重要。例如，<strong>残差连接</strong>将层的输入与其输出相加，以此防止信息和学习信号在多层传递过程中衰减。在GPT-2中，每个模块会两次运用此技术，从而有效训练更深的网络堆叠。</p>`,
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
		title: '层归一化',
		content: `<p><strong>层归一化</strong>通过调整输入数值使其均值和方差保持稳定，从而有效提升训练与推理过程的稳定性。该技术能降低模型对初始权重的敏感性，并提升其学习效率。在GPT-2中，层归一化分别应用于自注意力层前、MLP前，并在最终输出前额外执行一次。</p>`,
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
		content: `<p>在训练过程中，<strong>Dropout</strong>会随机断开部分数值间的连接，以防止模型对特定模式产生过拟合。这有助于模型学习泛化能力更强的特征。GPT-2采用了此技术，但较新的大语言模型通常将其省略，因为其训练数据规模巨大，过拟合问题相对不显著。在推理阶段，Dropout会被禁用。</p>`,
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
