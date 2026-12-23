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
			在 Transformer 出现之前，序列建模主要依赖循环神经网络（RNN）：它按时间步逐个读取词元，并把历史信息压缩进隐藏状态。
			这种串行结构带来三个主要问题：长序列计算慢、梯度容易消失或爆炸、难以直接访问很久之前的信息。Transformer
			用自注意力让任意两个位置直接交互，并且整段序列可以并行计算，从而缓解了这些问题。
		</p>
		<p>
			Qwen2.5-0.5B-Instruct 系列模型是文本生成型 Transformer 的典型代表。本 Transformer 解析器采用
			<a
				href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
				title="Hugging Face"
				target="_blank">Qwen2.5-0.5B-Instruct</a
			>
			驱动，该版本包含约 5 亿参数。尽管体积较小，但它采用了 RoPE、GQA、SwiGLU 与 RMSNorm 等当前主流大模型的关键架构组件，
			非常适合理解基础概念。
		</p>
		<p>
			虽然主流模型都采用“嵌入层 → 堆叠 Transformer 模块 → 输出概率层”的整体骨架，但具体组件在近几年的演进中已经形成多条技术路线：
			GPT-2 / GPT-3 代表经典的 MHA + LayerNorm + GELU + 学习式位置编码；Llama 3、Qwen2.5、Mistral 7B 与 Gemma 2 普遍采用
			RoPE、RMSNorm、门控 MLP 与 GQA；DeepSeek-V3 则进一步使用 MLA 压缩 KV Cache，并用 MoE 替换大部分稠密 MLP。
			下表给出主流模型的总览，后文会在对应章节中展开对比（表中 Qwen2.5 指本解析器使用的 0.5B-Instruct）。
		</p>
		<div class="table-scroll">
			<table class="compare-table">
				<thead>
					<tr>
						<th>模型</th>
						<th>注意力</th>
						<th>位置编码</th>
						<th>归一化</th>
						<th>MLP</th>
						<th>词表</th>
					</tr>
				</thead>
				<tbody>
					<tr>
						<td>GPT-2 / GPT-3</td>
						<td>MHA</td>
						<td>学习式绝对位置编码</td>
						<td>LayerNorm</td>
						<td>GELU（4× 稠密 FFN）</td>
						<td>50,257</td>
					</tr>
					<tr>
						<td>Llama 3</td>
						<td>GQA</td>
						<td>RoPE</td>
						<td>RMSNorm</td>
						<td>SwiGLU</td>
						<td>128,256</td>
					</tr>
					<tr>
						<td>Qwen2.5-0.5B</td>
						<td>GQA（14Q / 2KV）</td>
						<td>RoPE（θ=1,000,000）</td>
						<td>RMSNorm</td>
						<td>SwiGLU</td>
						<td>151,936</td>
					</tr>
					<tr>
						<td>DeepSeek-V3</td>
						<td>MLA</td>
						<td>RoPE（解耦旋转维度）</td>
						<td>RMSNorm</td>
						<td>SwiGLU-MoE</td>
						<td>129,280</td>
					</tr>
					<tr>
						<td>Gemma 2</td>
						<td>GQA + 局部/全局交替</td>
						<td>RoPE</td>
						<td>RMSNorm（Pre+Post）</td>
						<td>GeGLU</td>
						<td>256,000</td>
					</tr>
					<tr>
						<td>Mistral 7B</td>
						<td>GQA + 滑动窗口</td>
						<td>RoPE</td>
						<td>RMSNorm</td>
						<td>SwiGLU</td>
						<td>32,000</td>
					</tr>
				</tbody>
			</table>
		</div>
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
		<div class="compare-box">
			<div class="compare-title">三大组件的主流实现差异</div>
			<p>
				<strong>嵌入层：</strong>GPT-2 / GPT-3 使用 50,257 词表、768 维（GPT-2 Small）以及学习式绝对位置编码；Llama 3
				使用 128,256 词表和 4,096 维；Qwen2.5-0.5B 使用 151,936 词表和 896 维，并通过 RoPE 在注意力层注入位置。
			</p>
			<p>
				<strong>Transformer 模块：</strong>经典 GPT 使用 Pre-Norm + LayerNorm + GELU + MHA；现代开源模型大多采用 Pre-Norm +
				RMSNorm + SwiGLU/GeGLU + GQA；DeepSeek-V3 则使用 MLA 与 MoE；Gemma 2 还会在每个子层前后各做一次归一化。
			</p>
			<p>
				<strong>概率输出层：</strong>词表大小直接决定 logits 的维度。Qwen2.5-0.5B 将输入嵌入与输出投影绑定，以约 1.36
				亿参数覆盖 151,936 个词元；Llama 3、DeepSeek-V3 等则使用独立的输出矩阵。
			</p>
		</div>
		<div class="compare-box">
			<div class="compare-title">Transformer 家族的三种主流主干结构</div>
			<p>
				<strong>Encoder-Decoder（2017 原始 Transformer、T5 等）：</strong>Encoder
				使用双向自注意力，Decoder 使用带因果掩码的自注意力，并通过交叉注意力读取 Encoder 输出。训练时目标序列右移后可以并行预测；推理时逐词生成。原始
				Transformer Base 使用 6 层、512 维、8 个头；Base 与 Big 分别约 65M 与 213M 参数。
			</p>
			<p>
				<strong>Decoder-only（GPT、LLaMA、Qwen、Mistral）：</strong>去掉 Encoder 与交叉注意力，只保留带因果掩码的
				Decoder 堆叠。同一套模块既理解上下文又预测下一个词元，是当前对话大模型的主流路线。
			</p>
			<p>
				<strong>Encoder-only（BERT）：</strong>只保留双向 Encoder，不使用因果掩码。预训练使用 Masked Language
				Model（随机遮盖 15% 词元，利用左右上下文恢复）和 Next Sentence
				Prediction，适合分类、抽取式问答等理解任务，不做自回归文本生成。
			</p>
			<p>
				<strong>BERT 规模：</strong>BERT-Base 为 12 层、768 维、12 个头；BERT-Large 为 24 层、1024 维、16
				个头；使用 WordPiece 分词，词表约 30,000，位置编码为最多 512 个学习式绝对位置。
			</p>
		</div>
	</div>

	<div class="article-section" id="embedding" data-click="article-embedding">
		<h2>嵌入层</h2>
		<p>
			假设您希望使用Transformer模型生成文本。您需要添加如下提示词：<code
				>“今天天气很好，我们一起去”</code
			>。该输入需转换为模型可识别处理的格式，此时嵌入技术便开始发挥作用：它将文本转化为模型可处理的数值化表征。
			若要将提示词转换为嵌入向量，我们需要：1）对输入进行分词处理，2）获取词元嵌入，3）在注意力层通过 RoPE 编码位置信息。
			接下来让我们逐步解析这些操作的具体实现。
		</p>
		<div class="figure">
			<img src="./article_assets/embedding.png" width="72%" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">1</span>.
			展开嵌入层视图，展示输入提示词如何被转换为向量表征。该处理流程包含<span class="fig-numbering"
				>(1)</span
			>分词处理、(2)词元嵌入、(3)RoPE 位置编码，以及(4)最终嵌入生成（Qwen2.5 将“今天天气很好，我们一起去”切分为 6 个词元；它不把位置向量加到词嵌入上，而是在注意力层旋转 Q / K，最终嵌入直接取自词嵌入查找表）。
		</div>
	</div>

	<div class="article-subsection">
		<h3>步骤一：分词处理</h3>
		<p>
			分词处理是将输入文本分解为更小、更易处理的单元（称为词元）的过程。这些词元可以是单词或子词：中文输入通常会被拆分为字或常见词组。
			所有词元的完整词汇表在模型训练前就已确定：Qwen2.5 的词汇表包含<code
				>151,936</code
			>个独立词元。将输入文本拆分为具有独立ID的词元后，我们便可从嵌入中获取其向量表征。
		</p>
		<div class="compare-box">
			<div class="compare-title">主流模型的词表规模</div>
			<p>
				<strong>GPT-2 / GPT-3：</strong>50,257 个词元；<strong>Llama 3：</strong>128,256；<strong
					>Qwen2.5：</strong
				>151,936；<strong>DeepSeek-V3：</strong>129,280；<strong>Gemma 2：</strong>256,000；<strong
					>Mistral 7B：</strong
				>32,000。
			</p>
			<p>
				更大的词表通常能把中文等多语言文本切分成更少的词元、缩短序列长度，但也会增大嵌入矩阵与输出层的参数量；小模型往往通过共享输入/输出嵌入来抵消这部分开销。
			</p>
		</div>
	</div>
	<div class="article-subsection" id="article-token-embedding">
		<h3>步骤二：词元嵌入</h3>
		<p>
			Qwen2.5-0.5B-Instruct 将词汇表中的每个词元表示为896维向量；向量维度取决于具体模型。这些嵌入向量存储在<code
				>(151,936, 896)</code
			>形状的矩阵中，包含约1.36亿个参数！该庞大矩阵使模型能够为每个词元赋予语义信息。
		</p>
		<div class="compare-box">
			<div class="compare-title">嵌入维度与权重绑定</div>
			<p>
				<strong>GPT-2 Small：</strong>768 维，输入嵌入与输出投影共享权重（weight tying）。
			</p>
			<p>
				<strong>Llama 3 8B：</strong>4,096 维，输入嵌入与 LM Head 使用独立矩阵。
			</p>
			<p>
				<strong>Qwen2.5-0.5B：</strong>896 维，输入嵌入与输出投影共享权重，因此约 1.36
				亿参数的嵌入矩阵同时也是输出层的一部分。
			</p>
			<p>
				<strong>DeepSeek-V3：</strong>7,168 维，输出投影独立；模型的主要参数集中在 MoE 专家层而非嵌入层。
			</p>
		</div>
	</div>
	<div class="article-subsection" id="article-positional-embedding">
		<h3>步骤三：位置编码</h3>
		<p>
			自注意力本身对输入顺序是置换不变的（permutation invariant）：如果没有位置编码，“猫追狗”和“狗追猫”对注意力层来说只是同一组词元的集合。
			位置编码负责把顺序信息注入模型；原始 Transformer 将正弦/余弦位置向量加到词元嵌入上，而 Qwen2.5
			使用旋转位置编码（RoPE），不额外增加位置向量，而是在注意力计算时根据词元位置对 Query 和 Key 施加旋转。
		</p>
		<div class="compare-box">
			<div class="compare-title">主流模型的位置编码方案</div>
			<p>
				<strong>GPT-2 / GPT-3：</strong>学习式绝对位置编码，直接与词元嵌入相加；GPT-2 的上下文长度为 1,024，GPT-3 为
				2,048，超出训练长度的外推能力有限。
			</p>
			<p>
				<strong>Llama 3 / Qwen2.5 / Mistral 7B / Gemma 2：</strong>RoPE 在注意力计算中旋转 Query 和 Key，使点积自然依赖相对位置；Qwen2.5
				使用 1,000,000 的基频并支持 32,768 上下文。
			</p>
			<p>
				<strong>DeepSeek-V3：</strong>MLA 中只有解耦的 64 维 RoPE 分量参与位置旋转，其余 Q/K 维度保持位置无关，兼顾低秩压缩与位置表达。
			</p>
			<p>
				<strong>其他路线：</strong>BLOOM、MPT 等模型曾采用 ALiBi，通过在注意力分数上加入与距离成正比的偏置来编码位置，而不是旋转向量或学习位置表。
			</p>
		</div>
		<p>
			RoPE 的直观做法是把每个注意力头的维度两两配成二维平面，再按位置旋转 Q 和 K：位置为 <code>m</code> 的 Query 旋转
			<code>m·θ</code>，位置为 <code>n</code> 的 Key 旋转 <code>n·θ</code>，两者点积时只剩下相对角度
			<code>(m−n)·θ</code>，因此注意力分数天然只依赖相对距离。RoPE 只作用于 Q 和 K，不作用于 V，并且在 Q/K
			经过线性投影之后施加；随着相对距离增大，旋转后的内积上界会逐渐衰减，这让远距离词元的关联在数值上自然减弱。
		</p>
		<p>
			原始 Transformer 的正弦/余弦位置编码公式为 <code>PE(pos, 2i) = sin(pos / 10000^(2i/d_model))</code> 与
			<code>PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))</code>，不同维度对应不同频率，使模型能够同时分辨相邻位置和较远位置；
			这种编码只计算一次，可在训练和推理中复用。
		</p>
	</div>
	<div class="article-subsection">
		<h3>步骤四：最终嵌入</h3>
		<p>
			与 GPT-2 将词元编码与位置编码相加不同，Qwen2.5 的最终词元嵌入直接取自嵌入查找表，位置信息稍后由注意力层中的 RoPE 注入。这种融合方式同样能够同时表达词元语义与其在序列中的位置关系。
		</p>
		<p>
			更一般地，采用 RoPE 的 Llama 3、Qwen2.5、Mistral 7B、Gemma 2 与 DeepSeek-V3 的最终词元嵌入都只来自词元嵌入查找表；位置旋转发生在每一层的注意力内部，因此同一个词元向量可以在不同上下文位置复用。
		</p>
	</div>

	<div class="article-section" data-click="article-transformer-block">
		<h2>Transformer 模块</h2>

		<p>
			Transformer架构的处理核心在于Transformer模块，该模块包含多头自注意力机制与多层感知机层。
			大多数模型由多个此类模块依次堆叠构成。词元表征从首模块至末模块逐层演化，使模型能够逐步构建对每个词元的深层理解。
			这种分层处理方法最终形成输入的高阶表征。我们正在解析的 Qwen2.5-0.5B-Instruct 模型包含<code
				>24</code
			>个此类模块。
		</p>
		<div class="compare-box">
			<div class="compare-title">主流模型的层数与堆叠规模</div>
			<p>
				<strong>GPT-2 / GPT-3：</strong>GPT-2 Small 为 12 层、768 维；GPT-3 175B 扩展到 96 层、12,288 维，但仍使用稠密
				MLP 与 MHA。
			</p>
			<p>
				<strong>Llama 3：</strong>8B 为 32 层、4,096 维；70B 为 80 层、8,192 维，并配合 GQA 控制 KV Cache。
			</p>
			<p>
				<strong>Qwen2.5-0.5B：</strong>24 层、896 维，是本解析器可视化展示的模型。
			</p>
			<p>
				<strong>DeepSeek-V3：</strong>61 层、7,168 维；前 3 层使用稠密 FFN，其余 58 层替换为 MoE 层。
			</p>
			<p>
				<strong>Gemma 2 / Mistral 7B：</strong>Gemma 2 的 9B 与 27B 版本分别为 42 层与 46 层；Mistral 7B 为 32 层、4,096 维。
			</p>
		</div>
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
				<img src="./article_assets/QKV.png" width="88%" />
				<div class="text-xs">
					<Katex
						displayMode
						math={`
		QKV_{ij} = ( \\sum_{d=1}^{896} \\text{Embedding}_{i,d} \\cdot \\text{Weights}_{d,j}) + \\text{Bias}_j
		`}
					/>
				</div>
			</div>
			<div class="figure-caption">
				图 <span class="attention">2</span>.
				基于原始嵌入计算Query、Key与Value矩阵。Qwen2.5 中每个词元的 896 维嵌入经过带偏置的线性投影，得到 896 维 Q、128 维 K 与 128 维 V（14 个 Query 头共享 2 组 KV 头，每组 64 维）。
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
			<div class="compare-box">
				<div class="compare-title">QKV 投影方式的模型差异</div>
				<p>
					<strong>GPT-2 / GPT-3：</strong>每个注意力头使用独立的 Q、K、V 投影矩阵；MHA 中 K/V 头数与 Q 头数相同。
				</p>
				<p>
					<strong>Llama 3 / Qwen2.5：</strong>先对隐藏状态做标准 QKV 线性投影，再按头拆分；Qwen2.5
					的注意力投影带有偏置项（与图中公式一致），并采用 GQA 共享 K/V 头。
				</p>
				<p>
					<strong>DeepSeek-V3：</strong>使用 MLA，不直接生成完整的 K/V 矩阵，而是先把隐藏状态压缩为低秩潜向量，再上投影得到
					K/V；同时把 Q/K 分为非位置（nope）与旋转位置（rope）两部分，从而在保留效果的同时显著压缩 KV Cache。
				</p>
			</div>
		</div>
		<div class="article-subsection-l2">
			<h4>Step 2: 多头拆分</h4>
			<p>
				<span class="q-color">Query</span>、<span class="k-color">Key</span>与
				<span class="v-color">Value</span>
				向量会被分割为多个注意力头——在 Qwen2.5-0.5B-Instruct 中划分为
				<code>14</code>个 Query 头，并采用分组查询注意力（GQA）：<code>2</code>组 Key/Value 头由这 14 个 Query 头共享（每组 7 个 Query 头），每个头的维度为 <code>64</code>。
				每个头独立处理嵌入向量的一个片段，从而捕捉不同的语法与语义关系。
				这种设计实现了多样化语言特征的并行学习，有效增强了模型的表征能力。
			</p>
			<div class="compare-box">
				<div class="compare-title">注意力头组织的四种主流方案</div>
				<p>
					<strong>MHA（多头注意力）：</strong>GPT-2 / GPT-3 使用，每个 Query 头都有独立的 Key/Value
					头。表达最灵活，但 KV Cache 最大。
				</p>
				<p>
					<strong>MQA（多查询注意力）：</strong>Falcon 等模型使用，所有 Query 头共享 1 组 K/V，大幅减少 KV
					Cache，但可能损失部分表达能力。
				</p>
				<p>
					<strong>GQA（分组查询注意力）：</strong>Llama 3（8B 为 32Q/8KV，70B 为 64Q/8KV）、Qwen2.5-0.5B（14Q/2KV）、Mistral
					7B（32Q/8KV）与 Gemma 2 使用。它在 MHA 与 MQA 之间折中，让多组 Query 头共享 K/V。
				</p>
				<p>
					<strong>MLA（多头潜在注意力）：</strong>DeepSeek-V2 / V3 使用。将 K/V
					压缩为低秩潜向量（DeepSeek-V3 的 KV 潜维度为 512），推理时再上投影还原，并配合解耦 RoPE，可显著降低长上下文的显存开销。
				</p>
				<p>
					<strong>头维度与头数：</strong>GPT-3 175B 为 96 头 × 128 维；Llama 3 8B 为 32 头 × 128 维；Qwen2.5-0.5B 为 14 头 ×
					64 维。头数决定并行关注模式的数量，头维度决定每种模式的表示宽度。
				</p>
			</div>
		</div>
		<div class="article-subsection-l2">
			<h4>Step 3: 掩码自注意力机制</h4>
			<p>
				在每个注意力头中，我们会执行掩码自注意力计算。
				该机制使模型能够通过聚焦输入序列的相关部分来生成文本，同时避免窥见后续词元的信息。
			</p>

			<div class="figure">
				<img src="./article_assets/attention.png" width="88%" align="middle" />
			</div>
			<div class="figure-caption">
				图 <span class="attention">3</span>.
				使用Query、Key与Value矩阵计算掩码自注意力（图中展示 14 个注意力头中的第 1 个头，依次为点积、缩放·掩码与 Softmax）。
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
			<p>
				实际计算时还有一个数值细节：点积分数会先除以 <code>√d_k</code> 再送入 softmax。Qwen2.5 每个头的
				<code>d_k = 64</code>，因此缩放因子为 8。如果不缩放，维度越大，点积的方差越大，softmax
				会变得过于尖锐，梯度也会变小，训练更难稳定。
			</p>
			<div class="compare-box">
				<div class="compare-title">掩码与上下文范围的模型差异</div>
				<p>
					<strong>标准因果掩码：</strong>GPT-2 / GPT-3、Llama 3、Qwen2.5 与 DeepSeek-V3
					都使用下三角因果掩码。Qwen2.5-0.5B 支持 32,768 上下文，注意力计算仍是完整因果注意力。
				</p>
				<p>
					<strong>滑动窗口注意力：</strong>Mistral 7B 使用 4,096 个词元的窗口，每个词元只关注最近的窗口内内容，从而降低长序列的计算与
					KV Cache 开销，但无法直接注意到窗口之外的更早词元。
				</p>
				<p>
					<strong>局部/全局交替：</strong>Gemma 2 在局部滑动窗口（4,096）与全局注意力（8,192）之间交替，兼顾局部效率与长程信息传递。
				</p>
				<p>
					<strong>MLA 与掩码：</strong>DeepSeek-V3 的 MLA 改变的是 K/V 的存储与投影方式，因果掩码本身仍按标准下三角执行。
				</p>
			</div>
		</div>
		<div class="article-subsection-l2">
			<h4>Step 4: 输出 & 拼接</h4>
			<p>
				模型使用掩码自注意力分数与<span class="v-color">Value</span
				>矩阵相乘，得到自注意力机制的<span class="purple-color">最终输出</span>。Qwen2.5 包含<code
					>14</code
				>个自注意力头，每个头输出 <code>64</code> 维向量，负责捕捉词元间不同的关联模式。这些头的输出经过拼接后恢复为 <code>896</code> 维，再通过线性投影层进行融合。
			</p>
			<div class="compare-box">
				<div class="compare-title">输出拼接与投影的主流配置</div>
				<p>
					<strong>GPT-3 175B：</strong>96 个头 × 128 维，拼接后为 12,288 维，与模型隐藏维度一致，再经输出投影融合。
				</p>
				<p>
					<strong>Llama 3 8B：</strong>32 个头 × 128 维，拼接为 4,096 维。GQA 只减少 K/V 头数量，不改变每个 Query
					头输出的拼接方式。
				</p>
				<p>
					<strong>Qwen2.5-0.5B：</strong>14 个头 × 64 维，拼接为 896 维后投影回 896 维。
				</p>
				<p>
					<strong>DeepSeek-V3：</strong>MLA 有 128 个 Query 头，每个头输出 128 维的 Value 结果，拼接后再由输出投影映射回
					7,168 维；其 K/V 以低秩潜向量缓存，降低长序列显存占用。
				</p>
			</div>
		</div>
		<div class="article-subsection-l2">
			<h4>推理加速：KV Cache 与滑动窗口</h4>
			<p>
				训练时，Transformer 可以并行处理整段目标序列：把目标序列右移一位（以 <code>&lt;SOS&gt;</code>
				开头）一次性输入模型，在每个位置预测下一个词元，并与真实标签计算交叉熵，这种方式称为 teacher forcing。推理时没有真实目标，只能把上一步生成的词元追加到输入，逐步自回归生成。
			</p>
			<div class="compare-box">
				<div class="compare-title">KV Cache 如何工作</div>
				<p>
					自回归生成每一步只需要为新词元计算 Query；之前所有词元的 Key 和 Value 已经算过，可以缓存在显存中重复使用，这就是
					KV Cache。没有 KV Cache 时，每生成一个词元都要重新计算整段前缀的 Q/K/V；有了它，每步只需计算新词元并与缓存中的历史 K/V 做注意力。
				</p>
				<p>
					KV Cache 的大小随层数、序列长度和 KV 头数线性增长。MHA 为每个 Query
					头保存独立的 K/V；GQA 将 KV 头降到 Query 头的 1/7（Qwen2.5-0.5B 为 14Q/2KV）或 1/4（Llama 3 8B 为
					32Q/8KV）；MQA 只保留 1 组 K/V；MLA 则把 K/V 压缩成低秩潜向量，进一步降低长上下文显存开销。
				</p>
				<p>
					<strong>滚动缓存与分块预填充：</strong>Mistral 7B 的滑动窗口注意力只需要最近 <code>W = 4096</code>
					个词元的 K/V，因此可用 Rolling Buffer Cache 按写指针循环覆盖旧位置；处理长提示词时，使用 pre-fill +
					chunking 把提示词按窗口大小分块填充缓存，避免一次构造过大的注意力矩阵。
				</p>
			</div>
			<div class="compare-box">
				<div class="compare-title">滑动窗口注意力的感受野</div>
				<p>
					单层滑动窗口让每个词元只关注最近 W 个词元，但信息可以跨层传播：每增加一层可额外访问 W−1
					个更早词元，因此 N 层堆叠后的理论感受野约为 <code>W × N</code>，与卷积神经网络的感受野类似。Mistral 7B 使用
					<code>W = 4096</code>、32 层，在局部效率与长程信息流之间折中。
				</p>
				<p>
					Gemma 2 交替使用局部滑动窗口（4,096）与全局注意力（8,192），让部分层直接覆盖完整上下文；Qwen2.5 与 Llama 3
					则使用完整因果注意力配合 RoPE 上下文扩展。
				</p>
			</div>
		</div>
	</div>

	<div class="article-section" id="article-activation" data-click="article-mlp">
		<h3>MLP: 多层感知机</h3>

		<div class="figure">
			<img src="./article_assets/mlp.png" width="78%" align="middle" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">4</span>.
			使用多层感知机（MLP）将自注意力表征投影到更高维度，以增强模型的表征能力。Qwen2.5 采用 SwiGLU，将 896 维表示扩展到 4864 维后再投影回 896 维。
		</div>

		<p>
			当多个自注意力头捕捉到输入词元间的多样化关联后，拼接后的输出会传入多层感知机（MLP）以增强模型的表征能力。Qwen2.5 的 MLP 采用 SwiGLU：包含门控（gate）、上投影（up）与下投影（down）三次线性变换，
			其间通过 SiLU 门控机制控制信息通过程度。第一次线性变换将输入维度从 <code>896</code> 扩展到 <code>4864</code>，
			最后再投影回原始尺寸 <code>896</code>，确保后续网络层接收维度一致的输入。与自注意力机制不同，MLP 会独立处理每个词元，将其从一种表征映射至另一种表征。
		</p>
		<div class="compare-box">
			<div class="compare-title">主流 MLP / FFN 结构对比</div>
			<p>
				<strong>GPT-2 / GPT-3：</strong>使用 GELU 激活的稠密 FFN，中间维度通常为隐藏维度的 4 倍；GPT-3 175B 的
				d_ff 为 49,152，每个词元都会经过全部 FFN 参数。
			</p>
			<p>
				<strong>Llama 3：</strong>使用 SwiGLU 门控 MLP（gate、up、down 三次投影，SiLU 门控）；8B 为
				4,096 → 14,336 → 4,096。Mistral 7B 同样使用 SwiGLU（4,096 → 14,336 → 4,096）。
			</p>
			<p>
				<strong>Qwen2.5-0.5B：</strong>SwiGLU，896 → 4,864 → 896，中间维度约为隐藏维度的 5.4 倍。
			</p>
			<p>
				<strong>Gemma 2：</strong>使用 GeGLU，把 SwiGLU 中的 SiLU 门控替换为 GELU 门控。
			</p>
			<p>
				<strong>DeepSeek-V3：</strong>使用 SwiGLU 专家构成的 MoE 层。每个 MoE 层包含 256 个路由专家与 1
				个共享专家，每个词元选择 8 个路由专家加共享专家参与计算；总参数约 671B，但每个词元激活约
				37B。稠密 MLP 对所有词元使用同一套参数，MoE 则以更多总参数换取更低的单 token 计算量。
			</p>
			<p>
				<strong>Mistral 8x7B：</strong>稀疏 MoE，每个 Transformer 层包含 8 个 FFN 专家；门控是一个从
				4096 维映射到 8 个 logits 的线性层，每个词元只选择得分最高的 top-2 专家，经 softmax 归一化后加权求和。模型总参数约
				46.7B，但每个词元激活的参数约 12.9B，计算量接近 7B 稠密模型。
			</p>
			<p>
				<strong>MoE 设计要点：</strong>softmax 只在选中的 top-k 专家上计算，使权重在选中专家之间和为 1；这样既保留条件计算带来的容量，又让不同专家数量的模型更容易横向比较。
			</p>
		</div>
	</div>

	<div class="article-section" id="article-prob" data-click="article-prob">
		<h2>输出概率</h2>
		<p>
			当输入经过所有Transformer模块处理后，输出会通过最终线性层为词元预测做准备。该层将最终表征投影至<code
				>151,936</code
			>维空间， 词汇表中的每个词元在此空间都对应一个称为<code>逻辑值</code
			>的数值。由于任何词元都可能成为下一个词， 此过程让我们能够按可能性大小对这些词元进行排序。
			随后我们应用softmax函数将逻辑值转换为总和为1的概率分布，从而基于似然程度采样下一个词元。
		</p>
		<div class="compare-box">
			<div class="compare-title">词表与输出层的规模对比</div>
			<p>
				<strong>GPT-2 / GPT-3：</strong>50,257 维 logits；GPT-2 与输入嵌入共享输出矩阵。<strong>Llama 3：</strong
				>128,256 维，输出投影独立。
			</p>
			<p>
				<strong>Qwen2.5-0.5B：</strong>151,936 维，输出投影与输入嵌入共享权重，约 1.36 亿参数的嵌入矩阵复用作输出层。<strong
					>DeepSeek-V3：</strong
				>129,280 维，输出投影独立。
			</p>
			<p>
				<strong>Gemma 2：</strong>词表约 256,000；<strong>Mistral 7B：</strong>32,000。词表越大，输出投影与 softmax
				的计算量越大；小模型常用权重绑定来控制这部分参数规模。
			</p>
			<p>
				MoE 降低的是每个词元激活的专家参数，最终仍要针对整个词表计算 logits。温度、top-k、top-p
				等采样策略被所有主流模型通用，实际产品还会叠加重复惩罚、min-p、beam search 等额外策略。
			</p>
		</div>

		<div class="figure py-5">
			<img src="./article_assets/softmax.png" width="75%" />
		</div>
		<div class="figure-caption">
			图 <span class="attention">5</span>.
			词汇表中的每个词元都会根据模型输出的逻辑值被分配相应概率（图中 Temperature = 0.8、Top-k = 5 时，“今天天气很好，我们一起去”之后概率最高的候选为“公园”34.88%、“爬”34.36%、“看看”10.68% 等）。这些概率决定了各个词元成为序列中下一个词的可能性大小。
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
		<p>
			除了随机采样，也可以使用确定性策略：<code>greedy decoding</code> 每一步直接选择概率最大的词元，实现简单，但容易因为局部最优而错过更优的整句；<code>beam search</code>
			每一步保留概率最高的 B 条候选序列，在扩展后重新筛选，通常比贪心更稳，但计算量随 B 增大，生成结果也可能更保守。当前主流对话模型更多使用温度 +
			top-k / top-p 采样。
		</p>
	</div>

	<div class="article-section" data-click="article-advanced-features">
		<h2>进阶架构特性</h2>

		<p>
			Transformer模型包含多项提升性能的进阶架构特性。这些特性虽然对模型整体表现至关重要，但对于理解架构核心概念并非首要因素。RMSNorm、Dropout与残差连接是Transformer模型中的关键组件，尤其在训练阶段发挥重要作用。RMSNorm能稳定训练过程并加速模型收敛；Dropout通过随机失活神经元防止过拟合；残差连接使梯度能够直接在网络中传播，有效缓解梯度消失问题。
		</p>
		<div class="article-subsection" id="article-ln">
			<h3>RMSNorm</h3>

			<p>
				RMSNorm 是层归一化的一种变体，有助于稳定训练过程并提升收敛效率。它与标准层归一化的区别在于不减去均值，而是按输入向量的均方根（Root Mean Square）进行缩放，在稳定数值的同时减少计算开销。在每个Transformer模块中，RMSNorm会执行两次：一次在自注意力机制前，另一次在MLP层前；最终输出层前还会再执行一次。
			</p>
			<div class="figure">
				<img src="./article_assets/rmsnorm.png" width="94%" alt="RMSNorm 计算流程" />
			</div>
			<div class="figure-caption">
				图 <span class="attention">6</span>.
				RMSNorm 计算流程：对输入向量平方求均值、加 ε 后开方得到 RMS(x)，再逐元素归一化并乘以可学习缩放参数 γ。
			</div>
			<div class="rmsnorm-formula">
				<div class="formula-title">RMSNorm 的完整数学公式</div>
				<div class="formula-line">
					<Katex
						displayMode
						math={`\\mathrm{RMS}(x) = \\sqrt{\\frac{1}{d} \\sum_{i=1}^{d} x_i^2 + \\varepsilon}`}
					/>
				</div>
				<div class="formula-line">
					<Katex
						displayMode
						math={`y_i = \\frac{x_i}{\\mathrm{RMS}(x)} \\cdot \\gamma_i = \\frac{x_i}{\\sqrt{\\frac{1}{d} \\sum_{j=1}^{d} x_j^2 + \\varepsilon}} \\cdot \\gamma_i, \\quad i = 1, 2, \\ldots, d`}
					/>
				</div>
				<p class="formula-note">
					其中 <code>x ∈ ℝ<sup>d</sup></code> 是当前词元的隐藏状态向量（Qwen2.5-0.5B 中 <code>d = 896</code>），<code
						>ε = 10<sup>−6</sup></code
					> 用于防止除零，<code>γ ∈ ℝ<sup>d</sup></code> 是逐元素可学习的缩放参数（初始化为全 1）；<code
						>x_i / RMS(x)</code
					> 表示对向量每个维度分别除以同一个标量 RMS(x)，输出为 <code>y ∈ ℝ<sup>d</sup></code
					>。
				</p>
				<div class="formula-compare-label">与 LayerNorm 对照：LayerNorm 先减去均值并除以标准差，还会再加上偏置 β。</div>
				<div class="formula-line">
					<Katex
						displayMode
						math={`\\mu = \\frac{1}{d} \\sum_{i=1}^{d} x_i, \\quad \\sigma^2 = \\frac{1}{d} \\sum_{i=1}^{d} (x_i - \\mu)^2, \\quad \\mathrm{LayerNorm}(x)_i = \\frac{x_i - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} \\gamma_i + \\beta_i`}
					/>
				</div>
			</div>
			<div class="compare-box">
				<div class="compare-title">归一化方案的模型对比</div>
				<p>
					<strong>GPT-2 / GPT-3：</strong>使用标准 LayerNorm，同时减去均值并除以标准差，作用于每个词元的隐藏向量。
				</p>
				<p>
					<strong>Llama 3 / Qwen2.5 / Mistral 7B / DeepSeek-V3：</strong>使用 RMSNorm，只按均方根缩放，不计算均值，计算更简洁；Qwen2.5-0.5B
					的 RMSNorm 的 eps 为 1e-6，在每个模块的注意力前、MLP 前以及最终输出层前各执行一次。
				</p>
				<p>
					<strong>Gemma 2：</strong>采用 Pre + Post RMSNorm，在注意力/MLP 子层前后都做归一化，以稳定更深模型（9B 为 42 层，27B
					为 46 层）的训练。
				</p>
				<p>
					<strong>布局：</strong>原始 Transformer（2017）使用 Post-Norm；GPT-2 之后的主流 decoder-only 模型大多采用
					Pre-Norm，使深层梯度传播更稳定。
				</p>
			</div>
		</div>
		<div class="article-subsection" id="article-dropout">
			<h3>Dropout</h3>

			<p>
				Dropout是一种在训练过程中随机将部分模型权重置零的正则化技术，用于防止神经网络过拟合。该机制促使模型学习更具鲁棒性的特征，减少对特定神经元的依赖，从而提升网络对未见过数据的泛化能力。在模型推理阶段，Dropout会被禁用。Qwen2.5 通常将 Dropout 设为 0，本解析器中的 Dropout 步骤主要用于对应经典 Transformer 结构。
			</p>
			<div class="compare-box">
				<div class="compare-title">主流模型的 Dropout 配置</div>
				<p>
					<strong>原始 Transformer（2017）：</strong>Dropout = 0.1，用于注意力权重、子层输出以及嵌入之和等位置。
				</p>
				<p>
					<strong>GPT-2 / GPT-3：</strong>Dropout = 0.1；GPT-2 的注意力与残差子层中均应用 Dropout。
				</p>
				<p>
					<strong>Llama 3 / Qwen2.5 / Mistral 7B / DeepSeek-V3 / Gemma 2：</strong>预训练配置中 Dropout = 0。现代大模型更多依赖海量数据、权重衰减、归一化与 MoE
					负载均衡等手段来稳定和正则化训练。
				</p>
			</div>
		</div>
		<div class="article-subsection" id="article-residual">
			<h3>残差连接</h3>

			<p>
				残差连接最早于2015年在ResNet模型中提出。这一架构创新通过实现极深神经网络的训练，彻底改变了深度学习领域。本质上，残差连接是跨越一层或多层的快捷路径，将层的输入与其输出相加。该设计能有效缓解梯度消失问题，使得堆叠多个Transformer模块的深层网络更易训练。在 Qwen2.5 中，每个Transformer模块内部会使用两次残差连接：注意力子层输出与其输入相加，MLP子层输出再与其输入相加，确保梯度更顺畅地传播，并使浅层网络在反向传播过程中获得充分更新。
			</p>
			<div class="compare-box">
				<div class="compare-title">残差与归一化的布局差异</div>
				<p>
					<strong>Post-Norm（原始 Transformer 2017）：</strong>先做子层计算并加上残差，再执行 LayerNorm；深层训练对学习率和初始化更敏感。
				</p>
				<p>
					<strong>Pre-Norm：</strong>GPT-2 / GPT-3、Llama 3、Qwen2.5、Mistral 7B 与 DeepSeek-V3 采用。先归一化再进入注意力/MLP
					子层，残差支路保持恒等映射，梯度可以更直接地回传。
				</p>
				<p>
					<strong>Pre + Post Norm：</strong>Gemma 2 在每个子层的输入和输出处都使用 RMSNorm，再与残差相加，以提升深层模型的稳定性。
				</p>
			</div>
		</div>
		<div class="article-subsection" id="article-interpretability">
			<h3>延伸：如何“看见”模型内部？</h3>
			<p>
				除了通过注意力矩阵观察模型关注了哪些词元，研究者还发展出多种工具来分析隐藏状态和权重：例如对中间层提前做
				unembedding，观察预测如何逐层收敛；或者把 FFN 的权重看作大量 key-value 记忆，理解神经元如何存储和检索模式。
			</p>
			<div class="compare-box">
				<div class="compare-title">常见的内部机制观察视角</div>
				<p>
					<strong>Logit Lens：</strong>把每一层的隐藏状态提前乘以 LM Head，映射回词表空间。这样可以看到模型在第几层开始“猜出”下一个词元，以及中间层表征如何逐渐靠近最终答案。
				</p>
				<p>
					<strong>FFN 作为键值记忆：</strong>可以把 FFN 看作由大量 key-value 对组成的记忆库：隐藏状态与某个 key 匹配后，读取对应 value。这与注意力层的 QKV 检索形成呼应。
				</p>
				<p>
					<strong>语义方向：</strong>有研究在激活空间中定位“拒绝”“谄媚”等语义方向，通过加减向量改变模型行为；这说明隐藏状态中确实存在可分离、可操控的特征方向。
				</p>
				<p>
					<strong>梯度与特征可视化：</strong>对输入求损失梯度可以显示哪些输入维度最影响预测；通过优化输入或隐藏特征，可以可视化某个神经元/概念偏好的模式；在语言模型中也可以搜索能激发特定行为的提示词或嵌入。
				</p>
			</div>
		</div>
		<div class="compare-box">
			<div class="compare-title">延伸阅读与资料来源</div>
			<p>
				<strong>Transformer.pdf（Umar Jamil，CC BY-NC 4.0）：</strong>RNN 局限、正弦位置编码、Encoder/Decoder、teacher forcing、贪心与 beam search。
			</p>
			<p>
				<strong>LLaMA_Final.pdf（Umar Jamil，CC BY-NC 4.0）：</strong>RMSNorm、RoPE 的旋转与相对距离性质、KV Cache、MQA/GQA、SwiGLU。
			</p>
			<p>
				<strong>Mistral AI.pdf（Umar Jamil，CC BY-NC 4.0）：</strong>滑动窗口注意力、感受野、Rolling Buffer Cache、pre-fill/chunking、稀疏 MoE。
			</p>
			<p>
				<strong>BERT_Slides.pdf（Umar Jamil，CC BY-NC 4.0）：</strong>Encoder-only、MLM/NSP、BERT 与 GPT/LLaMA 的差异、微调任务。
			</p>
			<p>
				<strong>ML.pdf（Umar Jamil，CC BY-NC 4.0）：</strong>梯度显著性、特征可视化与语言模型可解释性方法。
			</p>
			<p>
				<strong>LLMunderstand.pptx（李宏毅）：</strong>Logit Lens、中间层表征、FFN 记忆与语义方向等可解释性视角。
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

	#description .table-scroll {
		margin: 1rem 0 1.5rem;
		overflow-x: auto;
	}

	#description .compare-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.82rem;
		line-height: 1.45;
	}

	#description .compare-table th,
	#description .compare-table td {
		padding: 0.45rem 0.55rem;
		border: 1px solid theme('colors.gray.200');
		text-align: left;
		vertical-align: top;
		color: theme('colors.gray.600');
	}

	#description .compare-table th {
		background: theme('colors.blue.50');
		color: theme('colors.gray.700');
		font-weight: 600;
		white-space: nowrap;
	}

	#description .compare-table tbody tr:nth-child(even) {
		background: theme('colors.gray.50');
	}

	#description .compare-box {
		margin: 1rem 0 1.25rem;
		padding: 0.75rem 1rem;
		border: 1px solid rgba(59, 130, 246, 0.18);
		border-radius: 0.5rem;
		background: rgba(59, 130, 246, 0.05);
		font-size: 0.9rem;
		line-height: 1.55;
	}

	#description .compare-box .compare-title {
		margin-bottom: 0.35rem;
		font-size: 0.9rem;
		font-weight: 600;
		color: theme('colors.blue.700');
	}

	#description .compare-box p {
		margin: 0.25rem 0;
	}

	#description .compare-box strong {
		color: theme('colors.gray.700');
	}

	#description .rmsnorm-formula {
		margin: 1rem 0 1.25rem;
		padding: 0.85rem 1rem 0.75rem;
		border: 1px solid rgba(124, 58, 237, 0.18);
		border-radius: 0.5rem;
		background: rgba(124, 58, 237, 0.04);
	}

	#description .rmsnorm-formula .formula-title {
		margin-bottom: 0.15rem;
		font-size: 0.9rem;
		font-weight: 600;
		color: theme('colors.purple.700');
	}

	#description .rmsnorm-formula .formula-line {
		overflow-x: auto;
		overflow-y: hidden;
		color: theme('colors.gray.800');
	}

	#description .rmsnorm-formula .katex-display {
		margin: 0.45rem 0;
	}

	#description .rmsnorm-formula .formula-note {
		margin: 0.45rem 0 0;
		font-size: 0.85rem;
		line-height: 1.65;
	}

	#description .rmsnorm-formula .formula-compare-label {
		margin-top: 0.65rem;
		padding-top: 0.55rem;
		border-top: 1px dashed theme('colors.gray.200');
		font-size: 0.82rem;
		color: theme('colors.gray.500');
	}
</style>
