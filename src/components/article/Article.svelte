<script>
	import tailwindConfig from '../../../tailwind.config';
	import resolveConfig from 'tailwindcss/resolveConfig';
	import Katex from '~/utils/Katex.svelte';
</script>

<div id="description">
	<div class="article-section" data-click="article-intro">
		<h1>Transformer是什么?</h1>

		<p>
			Transformer是一种神经网络架构，它从根本上改变了人工智能的技术实现。Transformer 在 2017
			年首次在开创性的论文
			<a
				href="https://dl.acm.org/doi/10.5555/3295222.3295349"
				title="ACM Digital Library"
				target="_blank">"Attention is All You Need"</a
			>
			被提出，然后迅速成为深度学习模型的首选架构, 给OpenAI's <strong>GPT</strong>, Meta's
			<strong>Llama</strong>, and Google's
			<strong>Gemini</strong>等模型注入了强大的力量。 除文本外, Transformer 也被应用在
			<a
				href="https://huggingface.co/learn/audio-course/en/chapter3/introduction"
				title="Hugging Face"
				target="_blank">音频生成</a
			>,
			<a
				href="https://huggingface.co/learn/computer-vision-course/unit3/vision-transformers/vision-transformers-for-image-classification"
				title="Hugging Face"
				target="_blank">图像识别</a
			>,
			<a href="https://elifesciences.org/articles/82819" title="eLife"
				>protein structure prediction</a
			>, and even
			<a
				href="https://www.deeplearning.ai/the-batch/reinforcement-learning-plus-transformers-equals-efficiency/"
				title="Deep Learning AI"
				target="_blank">游戏对弈</a
			>等领域, 在多领域中都展示了其强大的实力。
		</p>
		<p>
			从根本上说，基于Transformer的文本生成模型遵循<strong>下一词预测</strong>的基本原理：
			在获得用户输入的文本提示后，模型需要判断紧随其后的<em>最可能出现的词语</em>是什么。
			Transformer的核心创新与优势在于其采用的自注意力机制，该机制能够同时处理整个序列，
			并比以往任何架构都更有效地捕捉长程依赖关系。
		</p>
		<p>
			GPT-2系列模型是文本生成型Transformer的典型代表。本Transformer解析器采用<a
				href="https://huggingface.co/openai-community/gpt2"
				title="Hugging Face"
				target="_blank">GPT-2</a
			>（小规模版本）驱动，
			该版本包含1.24亿参数。尽管这并非最新或最强的Transformer模型，但其架构组件与核心原理与当前顶尖模型一脉相承，
			使之成为理解基础概念的理想入门载体。
		</p>
	</div>

	<div class="article-section" data-click="article-overview">
		<h1>Transformer 架构</h1>

		<p>所有文本生成型Transformer都包含以下<strong>三个核心组件</strong>：</p>
		<ol>
			<li>
				<strong class="bold-purple">嵌入层</strong
				>：将输入文本划分为称为词元的小单元（可以是单词或子词），这些词元被转换为称为嵌入的数值向量，用于捕捉词语的语义信息。
			</li>
			<li>
				<strong class="bold-purple">Transformer模块</strong
				>：作为模型处理与转换输入数据的基础构建单元，每个模块包含：
				<ul class="">
					<li>
						<strong>注意力机制</strong
						>——Transformer模块的核心组件，使词元之间能够相互通信，从而捕捉上下文信息及词间关联。
					</li>
					<li>
						<strong>多层感知机（MLP）</strong
						>——独立处理每个词元的前馈网络。注意力层的目标是在词元间传递信息，而MLP的目标则是优化每个词元的表征质量。
					</li>
				</ul>
			</li>
			<li>
				<strong class="bold-purple">概率输出层</strong
				>：最终的线性层与softmax层将处理后的嵌入转换为概率分布，使模型能够预测序列中的下一个词元。
			</li>
		</ol>
	</div>

	<div class="article-section" id="embedding" data-click="article-embedding">
		<h2>嵌入层</h2>
		<p>
			假设您希望使用Transformer模型生成文本。您需要添加如下提示词：<code
				>“Data visualization empowers users to”</code
			>。该输入需转换为模型可识别处理的格式，此时嵌入技术便开始发挥作用：它将文本转化为模型可处理的数值化表征。
			若要将提示词转换为嵌入向量，我们需要：1）对输入进行分词处理，2）获取词元嵌入，3）添加位置信息，最后4）将词元编码与位置编码相加得到最终嵌入。
			接下来让我们逐步解析这些操作的具体实现。
		</p>
		<div class="figure">
			<img src="./article_assets/embedding.png" width="65%" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">1</span>.
			展开嵌入层视图，展示输入提示词如何被转换为向量表征。该处理流程包含<span class="fig-numbering"
				>(1)</span
			>分词处理、(2)词元嵌入、(3)位置编码，以及(4)最终嵌入生成。
		</div>
	</div>

	<div class="article-subsection">
		<h3>步骤一：分词处理</h3>
		<p>
			分词处理是将输入文本分解为更小、更易处理的单元（称为词元）的过程。这些词元可以是单词或子词：<code
				>"Data"</code
			>
			与<code>"visualization"</code>分别对应独立词元，而<code>"empowers"</code>
			则被拆分为两个词元。所有词元的完整词汇表在模型训练前就已确定：GPT-2的词汇表包含<code
				>50,257</code
			>个独立词元。将输入文本拆分为具有独立ID的词元后，我们便可从嵌入中获取其向量表征。
		</p>
	</div>
	<div class="article-subsection" id="article-token-embedding">
		<h3>步骤二：词元嵌入</h3>
		<p>
			GPT-2（小规模版本）将词汇表中的每个词元表示为768维向量；向量维度取决于具体模型。这些嵌入向量存储在<code
				>(50,257, 768)</code
			>形状的矩阵中，包含约3900万个参数！该庞大矩阵使模型能够为每个词元赋予语义信息。
		</p>
	</div>
	<div class="article-subsection" id="article-positional-embedding">
		<h3>步骤三：位置编码</h3>
		<p>
			嵌入层还会编码每个词元在输入提示中的位置信息。不同模型采用各异的位置编码方法：GPT-2会从头训练自己的位置编码矩阵，将其直接整合到训练过程中。
		</p>
	</div>
	<div class="article-subsection">
		<h3>步骤四：最终嵌入</h3>
		<p>
			最后，我们将词元编码与位置编码相加，得到最终的嵌入表征。这种融合表征同时捕捉了词元的语义信息及其在输入序列中的位置关系。
		</p>
	</div>

	<div class="article-section" data-click="article-transformer-block">
		<h2>Transformer 模块</h2>

		<p>
			Transformer架构的处理核心在于Transformer模块，该模块包含多头自注意力机制与多层感知机层。
			大多数模型由多个此类模块依次堆叠构成。词元表征从首模块至末模块逐层演化，使模型能够逐步构建对每个词元的深层理解。
			这种分层处理方法最终形成输入的高阶表征。我们正在解析的GPT-2（小规模版本）模型包含<code
				>12</code
			>个此类模块。
		</p>
	</div>

	<div class="article-section" id="self-attention" data-click="article-attention">
		<h3>多头自注意力机制</h3>
		<p>
			自注意力机制使模型能够聚焦于输入序列中的相关部分， 从而捕捉数据中复杂的关联与依赖关系。
			接下来我们将逐步解析自注意力的计算过程。
		</p>
		<div class="article-subsection-l2">
			<h4>Step 1: Query, Key, and Value 矩阵</h4>

			<div class="figure pt-10">
				<img src="./article_assets/QKV.png" width="80%" />
				<div class="text-xs">
					<Katex
						displayMode
						math={`
		QKV_{ij} = ( \\sum_{d=1}^{768} \\text{Embedding}_{i,d} \\cdot \\text{Weights}_{d,j}) + \\text{Bias}_j
		`}
					/>
				</div>
			</div>
			<div class="figure-caption">
				图 <span class="attention">2</span>. 基于原始嵌入计算Query、Key与Value矩阵。
			</div>

			<p>
				每个词元的嵌入向量会被转换为三个向量： <span class="q-color">Query(Q)</span>、
				<span class="k-color">Key(K)</span>与
				<span class="v-color">Value(V)</span
				>。这些向量通过将输入嵌入矩阵与对应的可训练权重矩阵相乘而得。以下通过网页搜索的类比帮助我们理解这些矩阵的直观含义：
			</p>
			<ul>
				<li>
					<strong class="q-color font-medium">Query(Q)</strong
					>如同您在搜索引擎中输入的文字，代表您希望<em>“获取更多信息”</em>的目标词元。
				</li>
				<li>
					<strong class="k-color font-medium">Key(K)</strong
					>好比搜索结果中每个网页的标题，代表着查询向量可能关注的其他词元。
				</li>
				<li>
					<strong class="v-color font-medium">Value(V)</strong
					>则对应实际展示的网页内容。当我们将搜索词（Query）与相关结果（Key）匹配后，最终需要获取最相关网页的内容（Value）。
				</li>
			</ul>
			<p>
				通过使用这些QKV向量，模型可以计算注意力分数，从而确定在生成预测时每个词元应获得的关注程度。
			</p>
		</div>
		<div class="article-subsection-l2">
			<h4>Step 2: 多头拆分</h4>
			<p>
				<span class="q-color">Query</span>、<span class="k-color">Key</span>与
				<span class="v-color">Value</span>
				向量会被分割为多个注意力头——在GPT-2（小规模版本）中划分为
				<code>12</code>个头。每个头独立处理嵌入向量的一个片段，从而捕捉不同的语法与语义关系。
				这种设计实现了多样化语言特征的并行学习，有效增强了模型的表征能力。
			</p>
		</div>
		<div class="article-subsection-l2">
			<h4>Step 3: 掩码自注意力机制</h4>
			<p>
				在每个注意力头中，我们会执行掩码自注意力计算。
				该机制使模型能够通过聚焦输入序列的相关部分来生成文本，同时避免窥见后续词元的信息。
			</p>

			<div class="figure">
				<img src="./article_assets/attention.png" width="80%" align="middle" />
			</div>
			<div class="figure-caption">
				图 <span class="attention">3</span>. 使用Query、Key与Value矩阵计算掩码自注意力。
			</div>

			<ul>
				<li>
					<strong>注意力分数</strong>：<span class="q-color">Query</span> 与<span class="k-color"
						>Key</span
					>矩阵的点积运算决定了每个查询向量与键向量的匹配度，生成一个反映所有输入词元间关联程度的方阵。
				</li>
				<li>
					<strong>掩码处理</strong
					>：通过将注意力矩阵上三角区域的值设为负无穷，施加掩码以防止模型窥见后续词元。模型必须在不"偷看"未来信息的前提下学会预测下一个词元。
				</li>
				<li>
					<strong>Softmax转换</strong
					>：掩码处理后，通过softmax运算将注意力分数转换为概率分布，该运算对每个注意力分数取指数。矩阵每行之和为1，表征当前位置左侧所有词元的相关性权重。
				</li>
			</ul>
		</div>
		<div class="article-subsection-l2">
			<h4>Step 4: 输出 & 拼接</h4>
			<p>
				模型使用掩码自注意力分数与<span class="v-color">Value</span
				>矩阵相乘，得到自注意力机制的<span class="purple-color">最终输出</span>。GPT-2包含<code
					>12</code
				>个自注意力头，每个头负责捕捉词元间不同的关联模式。这些头的输出经过拼接后，将通过线性投影层进行融合。
			</p>
		</div>
	</div>

	<div class="article-section" id="article-activation" data-click="article-mlp">
		<h3>MLP: 多层感知机</h3>

		<div class="figure">
			<img src="./article_assets/mlp.png" width="70%" align="middle" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">4</span>.
			使用多层感知机（MLP）将自注意力表征投影到更高维度，以增强模型的表征能力。
		</div>

		<p>
			当多个自注意力头捕捉到输入词元间的多样化关联后，拼接后的输出会传入多层感知机（MLP）以增强模型的表征能力。MLP模块包含两次线性变换，
			其间通过GELU激活函数连接。第一次线性变换将输入维度从<code>768</code>提升四倍至<code>3072</code
			>，第二次线性变换则将维度压缩回原始尺寸<code>768</code
			>，确保后续网络层接收维度一致的输入。与自注意力机制不同，MLP会独立处理每个词元，将其从一种表征简单映射至另一种表征。
		</p>
	</div>

	<div class="article-section" id="article-prob" data-click="article-prob">
		<h2>输出概率</h2>
		<p>
			当输入经过所有Transformer模块处理后，输出会通过最终线性层为词元预测做准备。该层将最终表征投影至<code
				>50,257</code
			>维空间， 词汇表中的每个词元在此空间都对应一个称为<code>逻辑值</code
			>的数值。由于任何词元都可能成为下一个词， 此过程让我们能够按可能性大小对这些词元进行排序。
			随后我们应用softmax函数将逻辑值转换为总和为1的概率分布，从而基于似然程度采样下一个词元。
		</p>

		<div class="figure py-5">
			<img src="./article_assets/softmax.png" width="70%" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">5</span>.
			词汇表中的每个词元都会根据模型输出的逻辑值被分配相应概率。这些概率决定了各个词元成为序列中下一个词的可能性大小。
		</div>

		<p id="article-temperature" data-click="article-temperature">
			最终步骤是从概率分布中采样生成下一个词元。
			<code>temperature</code> 超参数在此过程中起着关键作用。从数学角度而言，这是非常简单的操作：
			只需将模型输出的逻辑值除以<code>temperature</code>参数值：
		</p>

		<ul>
			<li>
				<code>temperature = 1</code>：将逻辑值除以1不会改变softmax输出结果。
			</li>
			<li>
				<code>temperature &lt; 1</code
				>：较低温度会强化概率分布的尖锐程度，使模型输出更具确定性和可预测性。
			</li>
			<li>
				<code>temperature &gt; 1</code
				>：较高温度会生成更平滑的概率分布，为文本生成引入更多随机性——这被某些研究者称为模型的<em
					>“创造性”</em
				>。
			</li>
		</ul>

		<p id="article-sampling" data-click="article-sampling">
			此外，采样过程还可通过<code>top-k</code>与<code>top-p</code>参数进行精细化调控：
		</p>
		<ul>
			<li>
				<code>top-k采样</code>：将候选词元限定为概率最高的k个词元，过滤低概率选项。
			</li>
			<li>
				<code>top-p采样</code
				>：选取累计概率超过阈值p的最小词元集合，在保证多样性的同时仅让最可能的词元参与采样。
			</li>
		</ul>
		<p>
			通过调节<code>temperature</code>、<code>top-k</code>和<code>top-p</code
			>参数，您可以在确定性输出与多样性输出之间取得平衡，使模型行为精准契合具体需求。
		</p>
	</div>

	<div class="article-section" data-click="article-advanced-features">
		<h2>进阶架构特性</h2>

		<p>
			Transformer模型包含多项提升性能的进阶架构特性。这些特性虽然对模型整体表现至关重要，但对于理解架构核心概念并非首要因素。层归一化、Dropout与残差连接是Transformer模型中的关键组件，尤其在训练阶段发挥重要作用。层归一化能稳定训练过程并加速模型收敛；Dropout通过随机失活神经元防止过拟合；残差连接使梯度能够直接在网络中传播，有效缓解梯度消失问题。
		</p>
		<div class="article-subsection" id="article-ln">
			<h3>层归一化</h3>

			<p>
				层归一化有助于稳定训练过程并提升收敛效率。其工作原理是对特征维度上的输入进行标准化，确保激活值的均值与方差保持稳定。这种归一化操作能缓解内部协变量偏移问题，使模型更有效地学习并降低对初始权重的敏感性。在每个Transformer模块中，层归一化会执行两次：一次在自注意力机制前，另一次在MLP层前。
			</p>
		</div>
		<div class="article-subsection" id="article-dropout">
			<h3>Dropout</h3>

			<p>
				Dropout是一种在训练过程中随机将部分模型权重置零的正则化技术，用于防止神经网络过拟合。该机制促使模型学习更具鲁棒性的特征，减少对特定神经元的依赖，从而提升网络对未见过数据的泛化能力。在模型推理阶段，Dropout会被禁用。这意味着我们实际上使用的是经过训练的多个子网络的集成体，从而获得更优的模型性能。
			</p>
		</div>
		<div class="article-subsection" id="article-residual">
			<h3>残差连接</h3>

			<p>
				残差连接最早于2015年在ResNet模型中提出。这一架构创新通过实现极深神经网络的训练，彻底改变了深度学习领域。本质上，残差连接是跨越一层或多层的快捷路径，将层的输入与其输出相加。该设计能有效缓解梯度消失问题，使得堆叠多个Transformer模块的深层网络更易训练。在GPT-2中，每个Transformer模块内部使用两次残差连接：一次在MLP层之前，一次在之后，确保梯度更顺畅地传播，并使浅层网络在反向传播过程中获得充分更新。
			</p>
		</div>
	</div>
</div>

<style lang="scss">
	a {
		color: theme('colors.blue.500');

		&:hover {
			color: theme('colors.blue.700');
		}
	}

	.bold-purple {
		color: theme('colors.purple.700');
		font-weight: bold;
	}

	code {
		color: theme('colors.gray.500');
		background-color: theme('colors.gray.50');
		font-family: theme('fontFamily.mono');
	}

	.q-color {
		color: theme('colors.blue.400');
	}

	.k-color {
		color: theme('colors.red.400');
	}

	.v-color {
		color: theme('colors.green.400');
	}

	.purple-color {
		color: theme('colors.purple.500');
	}

	.article-section {
		padding-bottom: 2rem;
	}
	.architecture-section {
		padding-top: 1rem;
	}
	.video-container {
		position: relative;
		padding-bottom: 56.25%; /* 16:9 aspect ratio */
		height: 0;
		overflow: hidden;
		max-width: 100%;
		background: #000;
	}

	.video-container iframe {
		position: absolute;
		top: 0;
		left: 0;
		width: 100%;
		height: 100%;
	}

	#description {
		padding-bottom: 3rem;
		margin-left: auto;
		margin-right: auto;
		max-width: 78ch;
	}

	#description h1 {
		color: theme('colors.purple.700');
		font-size: 2.2rem;
		font-weight: 300;
		padding-top: 1rem;
	}

	#description h2 {
		// color: #444;
		color: theme('colors.purple.700');
		font-size: 2rem;
		font-weight: 300;
		padding-top: 1rem;
	}

	#description h3 {
		color: theme('colors.gray.700');
		font-size: 1.6rem;
		font-weight: 200;
		padding-top: 1rem;
	}

	#description h4 {
		color: theme('colors.gray.700');
		font-size: 1.6rem;
		font-weight: 200;
		padding-top: 1rem;
	}

	#description p {
		margin: 1rem 0;
	}

	#description p img {
		vertical-align: middle;
	}

	#description .figure-caption {
		font-size: 0.8rem;
		margin-top: 0.5rem;
		text-align: center;
		margin-bottom: 2rem;
	}

	#description ol {
		margin-left: 3rem;
		list-style-type: decimal;
	}

	#description li {
		margin: 0.6rem 0;
	}

	#description p,
	#description div,
	#description li {
		color: theme('colors.gray.600');
		line-height: 1.6;
	}

	#description small {
		font-size: 0.8rem;
	}

	#description ol li img {
		vertical-align: middle;
	}

	#description .video-link {
		color: theme('colors.blue.600');
		cursor: pointer;
		font-weight: normal;
		text-decoration: none;
	}

	#description ul {
		list-style-type: disc;
		margin-left: 2.5rem;
		margin-bottom: 1rem;
	}

	#description a:hover,
	#description .video-link:hover {
		text-decoration: underline;
	}

	.figure,
	.video {
		width: 100%;
		display: flex;
		flex-direction: column;
		align-items: center;
	}
</style>
