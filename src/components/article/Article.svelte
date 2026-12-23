<script>
	import tailwindConfig from '../../../tailwind.config';
	import resolveConfig from 'tailwindcss/resolveConfig';
	import Katex from '~/utils/Katex.svelte';
	import RnnVsTransformer from './labs/RnnVsTransformer.svelte';
	import AttentionLab from './labs/AttentionLab.svelte';
	import BackpropLab from './labs/BackpropLab.svelte';
	import SwiGluLab from './labs/SwiGluLab.svelte';
	import EmbeddingLab from './labs/EmbeddingLab.svelte';
	import BlockFlowLab from './labs/BlockFlowLab.svelte';
	import RmsNormLab from './labs/RmsNormLab.svelte';
	import SamplingLab from './labs/SamplingLab.svelte';
</script>

<div id="description">
	<nav class="article-toc" aria-label="文章目录">
		<span class="toc-title">本篇导览</span>
		<a href="#why-attention">为什么是注意力</a>
		<a href="#embedding">嵌入与 RoPE</a>
		<a href="#block-flow">模块数据流</a>
		<a href="#attention-lab">自注意力手算</a>
		<a href="#article-activation">SwiGLU MLP</a>
		<a href="#sampling-lab">输出采样</a>
		<a href="#article-ln">RMSNorm</a>
		<a href="#training">训练流程</a>
		<a href="#applications">应用生态</a>
	</nav>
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
		<div class="beginner-box">
			<div class="beginner-title">先看全貌：大模型如何生成下一个词元</div>
			<p>
				把 Transformer 想成一台“下一词元概率机”：它不会一次性写出整段回答，而是每次接收当前全部输入，经过一次前向计算，输出词表中每个词元成为下一个词的概率；选出一个词元后，把它接到输入末尾，再重复同样的过程。所谓“生成一段话”，本质上是这个循环执行了很多次。
			</p>
			<div class="overview-pipeline">
				<span class="pipe-step">输入文本</span>
				<span class="pipe-arrow">→</span>
				<span class="pipe-step">分词为词元 ID</span>
				<span class="pipe-arrow">→</span>
				<span class="pipe-step">查表得到 896 维向量</span>
				<span class="pipe-arrow">→</span>
				<span class="pipe-step accent">24 层 Transformer 模块</span>
				<span class="pipe-arrow">→</span>
				<span class="pipe-step">最终 RMSNorm</span>
				<span class="pipe-arrow">→</span>
				<span class="pipe-step accent">LM Head：151,936 个 logits</span>
				<span class="pipe-arrow">→</span>
				<span class="pipe-step">softmax 概率</span>
				<span class="pipe-arrow">→</span>
				<span class="pipe-step pick">采样下一个词元</span>
			</div>
			<p class="beginner-loop">
				<strong>循环箭头：</strong>新选出的词元会被追加到输入末尾，再回到第一步，直到生成结束符或达到长度上限。本页的动画与实验都围绕这条推理路径展开；模型如何被训练出来、如何微调，以及应用层如何检索资料，分别在后文的训练流程与应用章节说明。
			</p>
		</div>
		<p>
			虽然主流模型都采用“嵌入层 → 堆叠 Transformer 模块 → 输出概率层”的整体骨架，但具体组件在近几年的演进中已经形成多条技术路线：
			GPT-3 代表经典的 MHA + LayerNorm + GELU + 学习式位置编码；Llama 3、Qwen2.5、Mistral 7B 与 Gemma 2 普遍采用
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
						<td>GPT-3</td>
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
				<strong>嵌入层：</strong>GPT-3 使用 50,257 词表、12,288 维（175B）以及学习式绝对位置编码；Llama 3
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

		<div class="article-section" id="why-attention" data-click="article-rnn">
		<h2>从 RNN 到 Transformer：为什么是注意力？</h2>
		<p>
			在 2017 年之前，处理文本、语音等序列数据的主流方案是循环神经网络（RNN）。RNN 按时间步从左到右读取词元，每一步都把上一个隐藏状态
			<code>h<sub>t-1</sub></code> 与当前输入 <code>x<sub>t</sub></code> 混合，得到新的隐藏状态
			<code>h<sub>t</sub></code>。它天然契合序列顺序，却有两个难以绕开的瓶颈：
		</p>
		<ul>
			<li>
				<strong>串行依赖：</strong>第 t 步必须等第 t-1 步算完，整句话无法在时间维上并行；序列越长，训练和推理都越慢。
			</li>
			<li>
				<strong>信息压缩瓶颈：</strong>句首信息要经过很多次递推才能传到句尾，每一步都可能丢失细节，梯度也容易消失或爆炸。LSTM 与
				GRU 用门控机制缓解了遗忘问题，但没有消除串行计算。
			</li>
		</ul>
		<p>
			Transformer 换了一个思路：不再把历史压进一个隐藏状态，而是让每个位置的 Query 直接与所有前文位置的 Key
			做点积，按相关性加权读取 Value。这样任意两个位置之间的信息路径长度变成 <strong>O(1)</strong>，整段序列也可以一次并行计算。
			代价是注意力矩阵随序列长度呈 <strong>O(n²)</strong> 增长，长上下文推理还需要 KV Cache 缓存历史键值。
		</p>

		<RnnVsTransformer />

		<div class="table-scroll">
			<table class="compare-table">
				<thead>
					<tr>
						<th>方式</th>
						<th>计算方式</th>
						<th>任意两位置路径</th>
						<th>并行性</th>
						<th>长程依赖</th>
						<th>主要代价</th>
					</tr>
				</thead>
				<tbody>
					<tr>
						<td>RNN</td>
						<td>按时间步递推 h<sub>t</sub> = f(Wx<sub>t</sub> + Uh<sub>t-1</sub>)</td>
						<td>O(n) 次递推</td>
						<td>时间维串行</td>
						<td>易衰减 / 爆炸</td>
						<td>长序列训练慢、难并行</td>
					</tr>
					<tr>
						<td>LSTM / GRU</td>
						<td>门控更新记忆单元</td>
						<td>O(n) 次递推</td>
						<td>时间维串行</td>
						<td>比 RNN 好，仍受长度限制</td>
						<td>结构复杂、串行瓶颈仍在</td>
					</tr>
					<tr>
						<td>Transformer</td>
						<td>QKᵀ 打分 + softmax 加权求和</td>
						<td>O(1) 一次注意力</td>
						<td>序列维可并行</td>
						<td>直接交互，更长程</td>
						<td>注意力 O(n²)、KV Cache 显存</td>
					</tr>
					<tr>
						<td>线性 / 状态空间模型（Mamba 等）</td>
						<td>线性递推或卷积形式</td>
						<td>O(1) 状态传递</td>
						<td>可并行扫描</td>
						<td>长程建模较强</td>
						<td>精确检索与上下文复制弱于注意力</td>
					</tr>
				</tbody>
			</table>
		</div>
		<p>
			RNN、LSTM 与 Transformer 的逐步手算结构，可参考 Tom Yeh 的《AI by Hand》系列工作簿（MIT License），本页后续的三个互动实验也沿用了这种“把矩阵维度缩到最小、每步写清算式”的教学方式。
		</p>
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
		<p>
			<strong>一个便于理解的类比：</strong>词元像积木块，词元 ID 像储物柜编号，嵌入向量像每个词元对应的“语义坐标卡”。编号本身只是一个整数，不能直接做加减乘除；模型必须先用编号从嵌入表里取出坐标卡（向量），后续每一层运算才有连续的数值可以处理。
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
		<p>
			分词器采用子词（subword）方案，例如 BPE（Byte Pair Encoding）：它从高频字节或字符开始，反复把经常相邻出现的片段合并成一个词元。常见词可能一次切成一个词元，生僻词或专有名词会被拆成几个片段。拆得越细，词表越小但序列越长；词表越大，序列越短但嵌入矩阵越大。这也解释了为什么同一个中文词在不同模型里可能对应不同数量的词元。
		</p>
		<p>
			词元 ID 只是词表里的序号，例如“今天”是第 10430 号、“去”是第 896 号，这个数字大小没有语义含义，也不能表示“今天”和“去”谁更相近。
		</p>
		<div class="compare-box">
			<div class="compare-title">主流模型的词表规模</div>
			<p>
				<strong>GPT-3：</strong>50,257 个词元；<strong>Llama 3：</strong>128,256；<strong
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
		<p>
			取词元嵌入就是一次“按行号查表”：拿词元 ID 作为行索引，从 E 中取出对应的一行 896 维向量。它不需要逐元素乘法，几乎没有计算量；真正消耗算力的是后续 24 层模块中的矩阵乘法。向量里的每个数字本身没有固定的人类可读含义，是训练过程把语料中的共现规律压缩进这些方向与数值中。
		</p>
		<div class="compare-box">
			<div class="compare-title">嵌入维度与权重绑定</div>
			<p>
				<strong>GPT-3 175B：</strong>12,288 维，词表 50,257。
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
				<strong>GPT-3：</strong>学习式绝对位置编码，直接与词元嵌入相加；上下文长度为 2,048，超出训练长度的外推能力有限。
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
			与 GPT-3 等使用学习式绝对位置编码的模型不同，Qwen2.5 的最终词元嵌入直接取自嵌入查找表，位置信息稍后由注意力层中的 RoPE 注入。这种融合方式同样能够同时表达词元语义与其在序列中的位置关系。
		</p>
		<p>
			更一般地，采用 RoPE 的 Llama 3、Qwen2.5、Mistral 7B、Gemma 2 与 DeepSeek-V3 的最终词元嵌入都只来自词元嵌入查找表；位置旋转发生在每一层的注意力内部，因此同一个词元向量可以在不同上下文位置复用。
		</p>
	</div>
	<div class="article-subsection" id="embedding-lab">
		<h3>交互实验：分词、查表与 RoPE</h3>
		<p>
			下面用 7 个词元和 4 维向量演示文本进入模型前发生的事：先看分词器如何把句子切成词元并映射为 ID；再看如何按 ID 从嵌入矩阵中取出向量；最后观察 RoPE 如何根据位置旋转 Query 和 Key，让注意力分数只依赖两个词元之间的相对距离。实际模型是 896 维，这里缩小维度以便观察数值与方向。
		</p>
		<EmbeddingLab />
	</div>

	<div class="article-section" id="transformer-block" data-click="article-transformer-block">
		<h2>Transformer 模块</h2>

		<p>
			Transformer架构的处理核心在于Transformer模块，该模块包含多头自注意力机制与多层感知机层。
			大多数模型由多个此类模块依次堆叠构成。词元表征从首模块至末模块逐层演化，使模型能够逐步构建对每个词元的深层理解。
			这种分层处理方法最终形成输入的高阶表征。我们正在解析的 Qwen2.5-0.5B-Instruct 模型包含<code
				>24</code
			>个此类模块。
		</p>
		<p>
			每个 Transformer 模块都由两个子层组成，结构完全重复但参数各自独立：
			<strong>自注意力子层</strong>让同一序列里的词元互相交换信息，例如后面的词可以回看前面的词；
			<strong>MLP 子层</strong>对每个词元自己的向量做非线性加工，不与其他位置混合。两个子层外面各有一条残差连接，计算顺序都是“先做 RMSNorm，再送入子层，最后加回输入”（Pre-Norm）。数据流可以概括为：
		</p>
		<div class="formula-box">
			<div class="formula-label">一个 Transformer 模块（Pre-Norm 结构）</div>
			<div class="formula-line">
				<Katex
					displayMode
					math={`\\begin{aligned}
					a &= x + \\mathrm{Attn}\\big(\\mathrm{RMSNorm}(x)\\big) \\\\
					y &= a + \\mathrm{MLP}\\big(\\mathrm{RMSNorm}(a)\\big)
					\\end{aligned}`}
				/>
			</div>
			<div class="formula-desc">
				其中 x、a、y 的形状都是“序列长度 × 896”。自注意力负责跨词元汇聚上下文，MLP 负责逐词元深加工；残差保证信息与梯度可以沿着主干直接向后传递。
			</div>
		</div>
		<div class="compare-box">
			<div class="compare-title">主流模型的层数与堆叠规模</div>
			<p>
				<strong>GPT-3 175B：</strong>96 层、12,288 维，但仍使用稠密 MLP 与 MHA。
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
	<div class="article-subsection" id="block-flow">
		<h3>交互实验：一个模块内部的数据流</h3>
		<p>
			理解堆叠架构的关键，是先看清“一层到底做了什么”。下面的动画把一个 Transformer 模块拆成总览、注意力子层、MLP 子层和 24 层堆叠四个视角。请重点观察三件事：每个子层前都有 RMSNorm；两个子层外都有残差相加；无论经过多少层，每个词元的向量维度始终保持 896。
		</p>
		<BlockFlowLab />
		<div class="compare-box">
			<div class="compare-title">为什么现代大模型普遍采用 Pre-Norm</div>
			<p>
				原始 Transformer 采用 Post-Norm（子层计算并加残差之后再归一化）。层数加深后，Pre-Norm（先归一化，再进入子层，残差路径保持恒等）更容易让梯度从深层顺畅传回浅层，训练更稳定，因此 Llama、Qwen、Mistral、Gemma 等现代 decoder-only 模型基本都采用 Pre-Norm。代价是主干上的数值尺度可能逐层累积，所以最终输出前还会再执行一次 RMSNorm。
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
					<strong>GPT-3：</strong>每个注意力头使用独立的 Q、K、V 投影矩阵；MHA 中 K/V 头数与 Q 头数相同。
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
					<strong>MHA（多头注意力）：</strong>GPT-3 使用，每个 Query 头都有独立的 Key/Value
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
					<strong>标准因果掩码：</strong>GPT-3、Llama 3、Qwen2.5 与 DeepSeek-V3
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
		<div class="article-subsection-l2" id="attention-lab">
			<h4>动手实验：手算一个迷你多头注意力</h4>
			<p>
				上面的图展示了真实模型里的矩阵形状。为了看清每一步究竟在算什么，下面把维度缩到最小：3 个词元、每个 2 维、3
				个注意力头。依次点击六个步骤，可以看到 QKV 投影、缩放点积、因果掩码、Softmax、加权求和与多头拼接的完整过程；切换注意力头或关闭因果掩码，所有矩阵都会实时重算。
			</p>
			<AttentionLab />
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

		<h4 id="article-swiglu">SwiGLU 门控线性单元</h4>
		<p>
			经典 FFN 先做一次升维线性变换，再经过 ReLU 或 GELU 激活，最后用第二个矩阵降维。SwiGLU（Swish-Gated Linear Unit）在此基础上加入乘法门控：
			输入同时进入门控分支与内容分支，门控分支经 SiLU 激活后与内容分支逐元素相乘，再由下投影矩阵混合回模型维度。Qwen2.5、Llama 3 与 Mistral 7B
			都采用这一结构，且三个投影均不带偏置。
		</p>
		<div class="formula-box">
			<div class="formula-label">SwiGLU 的数学公式</div>
			<Katex
				displayMode
				math={`
\\begin{aligned}
\\sigma(z) &= \\frac{1}{1 + e^{-z}}, \\qquad \\mathrm{SiLU}(z) = z \\cdot \\sigma(z) = \\frac{z}{1 + e^{-z}} \\\\
z_{\\mathrm{gate}} &= x W_{\\mathrm{gate}}, \\qquad z_{\\mathrm{up}} = x W_{\\mathrm{up}} \\\\
h &= \\mathrm{SiLU}(z_{\\mathrm{gate}}) \\odot z_{\\mathrm{up}} \\\\
y &= h W_{\\mathrm{down}} = \\big(\\mathrm{SiLU}(x W_{\\mathrm{gate}}) \\odot (x W_{\\mathrm{up}})\\big) W_{\\mathrm{down}}
\\end{aligned}
`}
			/>
			<p class="formula-desc">
				在 Qwen2.5-0.5B 中，<code>x ∈ ℝ<sup>896</sup></code>，<code>z_gate、z_up、h ∈ ℝ<sup>4864</sup></code>，<code
					>W_gate、W_up ∈ ℝ<sup>896×4864</sup></code
				>，<code>W_down ∈ ℝ<sup>4864×896</sup></code>，<code>y ∈ ℝ<sup>896</sup></code>；<code>⊙</code>
				表示逐元素相乘（Hadamard 积），三个投影均不带偏置。
			</p>
		</div>
		<p>
			门控分支 <code>x W_gate</code> 产生“通过权重”，内容分支 <code>x W_up</code> 产生候选内容。两者先各自升到 4864 维，然后计算
			<code>h = SiLU(z_gate) ⊙ z_up</code>：每个隐藏维度 k 都用 <code>SiLU(z_gate,k)</code> 乘以
			<code>z_up,k</code>。SiLU 在 0 附近平滑过渡，负值不会被直接截断为 0，而是保留一个接近 0 的负值，因此门控可以连续地放大、保留、削弱甚至反转某个通道。最后
			<code>W_down</code> 把 4864 维隐藏表示混合并压回 896 维，得到这一层 MLP 的输出。
		</p>
		<p>
			与“线性 → GELU/ReLU → 线性”的经典 FFN 相比，SwiGLU 通过相乘让两条线性投影交互，增强了非线性表达能力；代价是多出一个与 <code>W1</code>
			同形状的门控矩阵。因此在隐藏维度相同的情况下，SwiGLU 的参数和计算量约为经典两层 FFN 的 1.5 倍。Qwen2.5-0.5B 每层 MLP
			的参数量为 <code>3 × 896 × 4864 = 13,074,432</code>，24 层合计约 3.14 亿。与注意力层一样，MLP
			对序列中的每个词元独立计算，再通过残差连接加回隐藏状态。
		</p>

		<SwiGluLab />

		<div class="compare-box">
			<div class="compare-title">主流 MLP / FFN 结构对比</div>
			<p>
				<strong>GPT-3：</strong>使用 GELU 激活的稠密 FFN，中间维度通常为隐藏维度的 4 倍；GPT-3 175B 的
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
		<p>
			<strong>logits 不是概率：</strong>它可以是正数、负数，也没有总和为 1 的约束，只表示词元之间相对的“倾向分数”。softmax 用指数函数把所有 logits 变成正数再归一化，因此 logit 相差 1 并不会让概率相差 1，而是按指数比例放大。最终选中哪个词元，取决于下面的分布形态、过滤规则与采样方式，而不是只看原始分数的最大值。
		</p>
		<div class="compare-box">
			<div class="compare-title">词表与输出层的规模对比</div>
			<p>
				<strong>GPT-3：</strong>50,257 维 logits。<strong>Llama 3：</strong>128,256 维，输出投影独立。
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
		<p>
			生成是一个循环：每次前向计算只产生一个位置的输出向量，经 LM Head 和 softmax 得到下一个词元的概率分布，选出词元后将其追加到输入序列末尾，再运行下一步。由于历史词元的 Key / Value 会被缓存（KV
			Cache），后续步骤通常不需要重新计算整个前缀，只需为新加入的词元计算注意力，这也是推理速度远快于重新跑整段序列的原因。循环在采样到结束符（EOS）或达到
			max_new_tokens 上限时停止。
		</p>
	</div>
	<div class="article-subsection" id="sampling-lab">
		<h3>交互实验：温度、Top-k / Top-p 与采样</h3>
		<p>
			下面的实验给出 6 个候选词及其 logits，可以拖动温度、Top-k、Top-p 滑块，观察概率如何变化、哪些候选被截断、最终如何用随机数落在累积概率区间里；也可以切换到温度对比，或观察贪心解码与
			Beam Search 的保留路径差异。图中数值是便于手算的示例，不是本页 Qwen 模型的实时输出。
		</p>
		<SamplingLab />
	</div>

	<div class="article-section" id="training" data-click="article-training">
		<h2>模型是怎么训练出来的？</h2>
		<p>
			前面的章节都在回答“模型如何计算”，但模型一开始只是随机初始化的权重。要把随机权重变成会答题、会对话的模型，需要反复执行同一个循环：
			<strong>前向传播</strong>得到预测，<strong>计算损失</strong>衡量预测与真实答案的差距，<strong>反向传播</strong>求出每个参数的梯度，再用<strong>梯度下降</strong>朝损失变小的方向更新参数。
		</p>
		<p>
			下面用一个小到可以手算的网络（2 个输入 → 2 个 tanh 隐藏单元 → 1 个 sigmoid 输出）走完一整步训练。点击各步骤可以观察中间数值与梯度矩阵；在最后一步还可以切换学习率，看看步长如何影响下降效果。
		</p>

		<BackpropLab />

		<div class="article-subsection-l2">
			<h4>从单个样本到语言模型：损失函数与训练循环</h4>
			<p>
				小网络里的二分类交叉熵，推广到语言模型就是预测下一个词元的交叉熵。训练时把整句话右移一位作为目标，模型在每个位置输出整个词表上的概率分布，损失函数取真实下一个词元概率的负对数平均：
			</p>
			<div class="formula-box">
				<div class="formula-label">自回归语言模型的训练目标</div>
				<Katex
					displayMode
					style=""
					math={`\\mathcal{L}(\\theta) = -\\frac{1}{T}\\sum_{t=1}^{T}\\log p_\\theta(x_t \\mid x_{<t})`}
				/>
				<p class="formula-desc">
					由于当前词元只能看到前文（因果掩码），同一个 batch 中所有位置的预测可以一次并行算出；反向传播再沿着同样的计算图，把损失信号传回词嵌入、注意力投影、MLP 与输出层。
				</p>
			</div>
			<div class="code-block">
				<div class="code-caption">训练循环的最小骨架（PyTorch 风格）</div>
				<pre><code>for batch in data_loader:
    logits = model(batch.input_ids)             # 1. 前向传播
    loss = cross_entropy(logits, batch.labels)  # 2. 计算损失
    loss.backward()                             # 3. 反向传播求梯度
    optimizer.step()                            # 4. 更新参数
    optimizer.zero_grad()                       # 5. 清空梯度</code></pre>
			</div>
		</div>

		<div class="article-subsection-l2">
			<h4>工业级训练流水线：四个阶段</h4>
			<div class="pipeline-grid">
				<div class="pipeline-card">
					<div class="pc-step">阶段 1 · 预训练</div>
					<div class="pc-title">Pre-training</div>
					<p>
						在海量无标注文本上做下一词预测。Qwen2.5 系列最高使用 <strong>18 万亿 token</strong>
						进行预训练，目标是让模型掌握语言规律、世界知识与基础推理能力。
					</p>
					<div class="pc-meta">损失：交叉熵 · 优化：AdamW + warmup/余弦衰减 · 并行：数据 / 张量 / 流水 / 专家并行</div>
				</div>
				<div class="pipeline-card">
					<div class="pc-step">阶段 2 · 监督微调</div>
					<div class="pc-title">SFT / Instruction Tuning</div>
					<p>
						用高质量的“指令 → 回答”对话数据继续训练，让模型学会遵循格式、角色与用户意图。损失只计算回答部分（对提示词位置做
						mask）。Qwen2.5-0.5B-Instruct 就是在基座模型上完成指令微调后的对话版本。
					</p>
					<div class="pc-meta">数据：数万到数百万条对话 · 形式与基座一致，只是多了一个对话模板</div>
				</div>
				<div class="pipeline-card">
					<div class="pc-step">阶段 3 · 偏好对齐</div>
					<div class="pc-title">RLHF / DPO</div>
					<p>
						让模型输出与人类偏好一致：有益、诚实、无害，并降低有害内容与胡编乱造。RLHF 先训练奖励模型再用 PPO
						优化策略；DPO 直接用“好回答 / 坏回答”偏好对优化语言模型，省去显式奖励模型。
					</p>
					<div class="pc-meta">目标：在保持能力的同时减少有害、谄媚与格式错误</div>
				</div>
				<div class="pipeline-card">
					<div class="pc-step">阶段 4 · 推理与部署</div>
					<div class="pc-title">Inference Optimization</div>
					<p>
						把训练好的权重变成能跑在产品里的服务：KV Cache 复用历史键值，GQA / MLA 压缩 KV 头，INT8/INT4
						量化减少显存，蒸馏与剪枝降低规模，ONNX Runtime / vLLM / llama.cpp 负责执行。
					</p>
					<div class="pc-meta">本页可视化用 ONNX Runtime 在浏览器里本地运行该模型</div>
				</div>
			</div>
			<div class="compare-box">
				<div class="compare-title">为什么预训练这么昂贵？</div>
				<p>
					<strong>数据规模：</strong>Chinchilla 的经验结论是训练 token 数约为参数量的 20
					倍时比较划算；但为了追求更强的通用能力，当前前沿模型往往会“过训练”更多 token。Qwen2.5-0.5B
					用 18 万亿 token 训练一个 5 亿参数的模型，远高于 20 倍经验值，这使其在同尺寸模型中表现更稳。
				</p>
				<p>
					<strong>算力与显存：</strong>一次前向 + 反向传播需要保存中间激活值，显存开销通常远大于单纯存放权重；因此大模型训练依赖
					BF16 混合精度、梯度累积、激活重计算（gradient checkpointing）与多卡并行。
				</p>
				<p>
					<strong>学习率与稳定性：</strong>学习率先 warmup 再余弦衰减；梯度裁剪、权重衰减（AdamW）、RMSNorm 和残差连接共同保证深层训练不发散。对于
					0.5B 这样的小模型，研究者也常通过 LoRA 在消费级显卡上完成轻量微调。
				</p>
			</div>
		</div>

		<div class="article-subsection-l2">
			<h4>参数高效微调：为什么不总是全量更新？</h4>
			<p>
				全量微调需要为所有参数保存梯度和优化器状态，显存开销约为权重本身的数倍。实际业务更常用
				<strong>LoRA</strong>（Low-Rank Adaptation）：冻结原始权重 <code>W</code>，在旁边插入两个小矩阵
				<code>B</code> 与 <code>A</code>，只训练它们的低秩乘积。
			</p>
			<div class="formula-box">
				<div class="formula-label">LoRA 的低秩增量</div>
				<Katex
					displayMode
					style=""
					math={`W' = W + BA,\\quad B \\in \\mathbb{R}^{d \\times r},\\ A \\in \\mathbb{R}^{r \\times k},\\quad r \\ll \\min(d, k)`}
				/>
				<p class="formula-desc">
					初始化时 B = 0，使训练起点与原始模型完全一致；通常 A 用随机高斯初始化。秩 r
					常取 8～64，可只挂到 W<sub>q</sub> / W<sub>k</sub> / W<sub>v</sub> / W<sub>o</sub> 或同时挂到
					MLP 投影上。推理时可以把 BA 合并回 W，不增加额外延迟。
				</p>
			</div>
			<div class="table-scroll">
				<table class="compare-table">
					<thead>
						<tr>
							<th>微调方式</th>
							<th>可训练参数</th>
							<th>显存 / 成本</th>
							<th>典型场景</th>
						</tr>
					</thead>
					<tbody>
						<tr>
							<td>全量微调 Full FT</td>
							<td>全部权重</td>
							<td>最高，需保存完整梯度与优化器状态</td>
							<td>持续预训练、领域分布大幅变化</td>
						</tr>
						<tr>
							<td>LoRA</td>
							<td>低秩增量 BA，通常占 0.1%～2%</td>
							<td>中等，可用单张消费级 GPU</td>
							<td>任务格式、风格、垂直领域适配</td>
						</tr>
						<tr>
							<td>QLoRA</td>
							<td>LoRA 增量 + 4-bit NF4 量化基座</td>
							<td>显存约为 LoRA 的 1/3～1/4</td>
							<td>单卡微调更大模型、显存受限</td>
						</tr>
						<tr>
							<td>Prompt / Prefix Tuning</td>
							<td>少量软提示向量</td>
							<td>最低</td>
							<td>快速实验、多任务共享同一基座</td>
						</tr>
					</tbody>
				</table>
			</div>
		</div>
	</div>

	<div class="article-section" id="advanced" data-click="article-advanced-features">
		<h2>进阶架构特性</h2>

		<p>
			Transformer模型包含多项提升性能的进阶架构特性。这些特性虽然对模型整体表现至关重要，但对于理解架构核心概念并非首要因素。RMSNorm、Dropout与残差连接是Transformer模型中的关键组件，尤其在训练阶段发挥重要作用。RMSNorm能稳定训练过程并加速模型收敛；Dropout通过随机失活神经元防止过拟合；残差连接使梯度能够直接在网络中传播，有效缓解梯度消失问题。
		</p>
		<div class="article-subsection" id="article-ln">
			<h3>RMSNorm</h3>

			<p>
				RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）是层归一化的一种变体，有助于稳定训练过程并提升收敛效率。它与标准层归一化的区别在于不减去均值，而是按输入向量的均方根（Root Mean Square）进行缩放，在稳定数值的同时减少计算开销。在每个Transformer模块中，RMSNorm会执行两次：一次在自注意力机制前，另一次在MLP层前；最终输出层前还会再执行一次。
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
			<p>
				<strong>用一句话记住它：</strong>把当前词元的 896 维向量整体除以它自己的“均方根”，让向量长度回到稳定范围，再乘上可学习的逐维缩放 γ。它不看其他词元，也不做减均值，因此实现比 LayerNorm 更简单。下面的动画把 4 维 toy 向量逐步展开，方便把公式里的每一步和具体数字对应起来。
			</p>
			<div class="article-subsection" id="rmsnorm-lab">
				<h4>交互实验：RMSNorm 的逐步计算</h4>
				<RmsNormLab />
			</div>
			<div class="compare-box">
				<div class="compare-title">归一化方案的模型对比</div>
				<p>
					<strong>GPT-3：</strong>使用标准 LayerNorm，同时减去均值并除以标准差，作用于每个词元的隐藏向量。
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
					<strong>布局：</strong>原始 Transformer（2017）使用 Post-Norm；现代主流 decoder-only 模型大多采用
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
					<strong>GPT-3：</strong>Dropout = 0.1；注意力与残差子层中均应用 Dropout。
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
					<strong>Pre-Norm：</strong>GPT-3、Llama 3、Qwen2.5、Mistral 7B 与 DeepSeek-V3 采用。先归一化再进入注意力/MLP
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

	<div class="article-section" id="applications" data-click="article-applications">
		<h2>从模型到应用：大模型如何落地？</h2>
		<p>
			训练好一个基础模型只是起点。要让它在真实业务里可靠地完成任务，通常不需要每次都重新训练整个模型：先用提示工程明确任务，再用
			RAG 接入外部知识，必要时用 LoRA / SFT 固化领域能力，少量事实错误可以通过模型编辑修正，复杂的多步任务则交给 Agent
			编排工具完成。下面这张“应用技术地图”把常见路线放在同一张坐标里。
		</p>

		<div class="app-grid">
			<div class="app-card">
				<div class="pc-step">技术 1 · 不改权重</div>
				<div class="pc-title">Prompt Engineering 提示工程</div>
				<p>
					通过系统提示、角色设定、少样本示例（few-shot）、思维链（Chain-of-Thought）与输出格式约束，引导模型完成任务。Qwen2.5-0.5B-Instruct
					等对话模型自带 ChatML 类模板，把 system / user / assistant 消息组织成模型熟悉的格式。
				</p>
				<div class="pc-meta">优点：零训练、迭代快 · 局限：受上下文长度限制，不能可靠记住大量私有知识</div>
			</div>
			<div class="app-card">
				<div class="pc-step">技术 2 · 接入知识</div>
				<div class="pc-title">RAG 检索增强生成</div>
				<p>
					先把文档切块并向量化存入向量库；用户提问时先检索最相关的片段，重排后拼进提示词，再让模型基于这些片段作答，并可标注来源。检索可以结合向量相似度与关键词（混合检索），适合企业知识库、客服与文档问答。
				</p>
				<div class="pc-meta">优点：知识实时更新、可溯源 · 局限：检索质量决定上限，需处理切块、召回与冲突</div>
			</div>
			<div class="app-card">
				<div class="pc-step">技术 3 · 固化能力</div>
				<div class="pc-title">SFT / LoRA 微调</div>
				<p>
					当提示词难以稳定约束格式、需要特定领域语气，或想把大模型能力蒸馏到更小的模型时，用 LoRA / QLoRA 做监督微调。冻结基座、只训练少量低秩参数，就能在消费级显卡上完成。
				</p>
				<div class="pc-meta">优点：行为稳定、可降低推理成本 · 局限：需要高质量数据与评测，会引入训练成本</div>
			</div>
			<div class="app-card">
				<div class="pc-step">技术 4 · 局部纠错</div>
				<div class="pc-title">Model Editing 模型编辑</div>
				<p>
					ROME、MEMIT 等方法先定位存储某条事实的 FFN 层，再对权重做低秩更新，让模型把“A 是 B”改成新事实，而尽量不影响其他知识。它适合修正少量过时或错误事实，不适合大规模知识更新。
				</p>
				<div class="pc-meta">优点：单条事实更新快、不增加推理开销 · 局限：连续编辑可能相互干扰，需测副作用</div>
			</div>
			<div class="app-card">
				<div class="pc-step">技术 5 · 多步任务</div>
				<div class="pc-title">Agent 智能体</div>
				<p>
					把 LLM 当作规划与决策核心，配合工具调用（搜索、代码执行、数据库、浏览器）、记忆与校验器，在“计划 → 行动 → 观察 → 反思”的循环中完成多步任务。Function Calling 与 MCP
					让模型以统一协议发现并调用外部工具。
				</p>
				<div class="pc-meta">优点：能操作真实世界与长流程任务 · 局限：调用成本高，需要权限控制、沙箱与完备日志</div>
			</div>
		</div>

		<div class="table-scroll">
			<table class="compare-table">
				<thead>
					<tr>
						<th>方式</th>
						<th>是否改权重</th>
						<th>知识 / 能力更新</th>
						<th>主要成本</th>
						<th>典型场景</th>
					</tr>
				</thead>
				<tbody>
					<tr>
						<td>Prompt Engineering</td>
						<td>否</td>
						<td>即时，靠上下文</td>
						<td>每次请求的 token 费用</td>
						<td>快速验证、格式约束、少样本任务</td>
					</tr>
					<tr>
						<td>RAG</td>
						<td>否</td>
						<td>更新向量库 / 搜索索引即可</td>
						<td>检索延迟 + 更长上下文</td>
						<td>企业私域问答、需要引用来源</td>
					</tr>
					<tr>
						<td>LoRA / SFT</td>
						<td>是（增量或全量）</td>
						<td>需重新训练</td>
						<td>标注数据 + GPU 训练 + 评测</td>
						<td>固定风格、工具调用、领域适配、小模型蒸馏</td>
					</tr>
					<tr>
						<td>Model Editing</td>
						<td>局部修改</td>
						<td>单条事实可快速更新</td>
						<td>定位与评测成本</td>
						<td>纠错少量事实、更新过时信息</td>
					</tr>
					<tr>
						<td>Agent</td>
						<td>通常否</td>
						<td>取决于工具返回结果</td>
						<td>多次模型 / 工具调用 + 编排</td>
						<td>多步研究、浏览器 / 代码 / 办公自动化</td>
					</tr>
				</tbody>
			</table>
		</div>

		<div class="compare-box">
			<div class="compare-title">选型顺序：从轻到重，先验证再投入</div>
			<p>
				<strong>第一步：</strong>能用 Prompt 解决就不要 RAG，能用 RAG 解决就不要微调。Prompt 与 RAG
				的迭代周期以分钟计，而微调需要构造数据集、训练、回归评测。
			</p>
			<p>
				<strong>第二步：</strong>当问题集中在“不知道最新事实 / 不知道私有文档”时优先 RAG；当问题集中在“输出风格不稳定、工具调用格式总出错、推理成本太高”时再考虑
				LoRA / SFT。
			</p>
			<p>
				<strong>第三步：</strong>无论哪条路线，上线前都需要一套可复现的评测集（evals），覆盖准确率、引用正确性、拒答与安全；上线后记录输入输出、工具调用与人工反馈，持续定位失败案例。对
				0.5B 这类小模型，评测还能帮助判断哪些任务应交给更大的模型或外部工具。
			</p>
		</div>

		<div class="compare-box">
			<div class="compare-title">延伸阅读与资料来源（图解智能）</div>
			<p>
				<strong>Tom Yeh《AI by Hand》系列工作簿（MIT License）：</strong>Rnn.xlsx、Multihead_Attention.xlsx、Transformer_Full_Stack.xlsx、Backpropgation.xlsx。本页三个互动实验（RNN vs Transformer、迷你多头注意力、2→2→1 反向传播）的数学结构与手算流程均参考该系列。
			</p>
			<p>
				<strong>《从零构建大模型》：</strong>从零实现分词、注意力、GPT 结构与训练循环，并介绍指令微调流程。
			</p>
			<p>
				<strong>《图解大模型：生成式AI原理与实战》：</strong>以图解方式串联 Transformer、训练流水线与生成式 AI 的应用实践。
			</p>
			<p>
				<strong>《大模型基础（完整版）》：</strong>系统梳理 Transformer、预训练、微调、RLHF、RAG、模型编辑与 Agent 等主题。
			</p>
			<p>
				<strong>《动手学深度学习（PyTorch 版）》：</strong>反向传播、优化器、注意力机制与代码实现的入门教材。
			</p>
			<p>
				<strong>《生成式人工智能》：</strong>生成模型的基本原理、提示与微调方法及应用案例。
			</p>
			<p>
				<strong>《麻省理工：深入理解深度学习》《线性代数的艺术》：</strong>分别从优化与泛化理论、矩阵几何直觉两个角度补充数学基础。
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

	#description .beginner-box {
		margin: 1.1rem 0 1.3rem;
		padding: 0.85rem 1rem 0.8rem;
		border: 1px solid rgba(124, 58, 237, 0.2);
		border-radius: 0.6rem;
		background: linear-gradient(135deg, rgba(245, 243, 255, 0.86), rgba(239, 246, 255, 0.7));
		font-size: 0.88rem;
		line-height: 1.7;
		color: theme('colors.gray.600');
	}

	#description .beginner-box .beginner-title {
		margin-bottom: 0.3rem;
		font-size: 0.92rem;
		font-weight: 700;
		color: theme('colors.violet.700');
	}

	#description .beginner-box p {
		margin: 0.3rem 0;
	}

	#description .overview-pipeline {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		gap: 0.28rem;
		margin: 0.55rem 0 0.5rem;
		padding: 0.5rem;
		border-radius: 0.45rem;
		background: rgba(255, 255, 255, 0.78);
		border: 1px dashed rgba(124, 58, 237, 0.24);
	}

	#description .pipe-step {
		display: inline-flex;
		align-items: center;
		padding: 0.28rem 0.5rem;
		border-radius: 0.36rem;
		border: 1px solid theme('colors.gray.200');
		background: #fff;
		font-size: 0.72rem;
		font-weight: 600;
		line-height: 1.35;
		color: theme('colors.gray.600');

		&.accent {
			border-color: rgba(124, 58, 237, 0.36);
			background: rgba(124, 58, 237, 0.08);
			color: theme('colors.violet.700');
		}

		&.pick {
			border-color: rgba(37, 99, 235, 0.36);
			background: rgba(37, 99, 235, 0.09);
			color: theme('colors.blue.700');
		}
	}

	#description .pipe-arrow {
		align-self: center;
		font-size: 0.72rem;
		color: theme('colors.violet.400');
		font-weight: 700;
	}

	#description .beginner-loop {
		margin: 0.35rem 0 0;
		font-size: 0.82rem;
		color: theme('colors.gray.600');

		strong {
			color: theme('colors.violet.700');
		}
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

	#description .article-section[id],
	#description .article-subsection[id],
	#description .article-subsection-l2[id] {
		scroll-margin-top: 4.5rem;
	}

	#description .article-toc {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem;
		margin: 0.25rem 0 1.75rem;
		padding: 0.6rem 0.75rem;
		border-radius: 0.6rem;
		border: 1px solid rgba(124, 58, 237, 0.16);
		background: rgba(250, 245, 255, 0.75);
	}

	#description .article-toc .toc-title {
		margin-right: 0.2rem;
		font-size: 0.74rem;
		font-weight: 700;
		letter-spacing: 0.04em;
		color: theme('colors.purple.700');
	}

	#description .article-toc a {
		padding: 0.18rem 0.52rem;
		border-radius: 999px;
		border: 1px solid theme('colors.gray.200');
		background: #fff;
		font-size: 0.75rem;
		color: theme('colors.gray.600');
		text-decoration: none;
		transition:
			border-color 0.15s,
			color 0.15s,
			background 0.15s;

		&:hover {
			border-color: theme('colors.purple.300');
			background: rgba(124, 58, 237, 0.06);
			color: theme('colors.purple.700');
			text-decoration: none;
		}
	}

	#description .formula-box {
		margin: 1rem 0 1.25rem;
		padding: 0.85rem 1rem 0.75rem;
		border: 1px solid rgba(124, 58, 237, 0.18);
		border-radius: 0.5rem;
		background: rgba(124, 58, 237, 0.04);
	}

	#description .formula-box .formula-label {
		margin-bottom: 0.15rem;
		font-size: 0.84rem;
		font-weight: 600;
		color: theme('colors.purple.700');
	}

	#description .formula-box .katex-display {
		margin: 0.45rem 0;
		overflow-x: auto;
		overflow-y: hidden;
		color: theme('colors.gray.800');
	}

	#description .formula-box .formula-desc {
		margin: 0.45rem 0 0;
		font-size: 0.86rem;
		line-height: 1.65;
		color: theme('colors.gray.600');
	}

	#description .code-block {
		margin: 1rem 0 1.25rem;
		border-radius: 0.5rem;
		overflow: hidden;
		border: 1px solid #1e293b;
		background: #0f172a;
	}

	#description .code-block .code-caption {
		padding: 0.45rem 0.8rem;
		font-size: 0.72rem;
		line-height: 1.4;
		color: #cbd5e1;
		background: #1e293b;
		border-bottom: 1px solid rgba(148, 163, 184, 0.2);
	}

	#description .code-block pre {
		margin: 0;
		padding: 0.75rem 0.85rem;
		overflow-x: auto;
		background: #0f172a;
	}

	#description .code-block code {
		display: block;
		background: transparent;
		color: #e2e8f0;
		font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
		font-size: 0.78rem;
		line-height: 1.65;
		white-space: pre;
	}

	#description .pipeline-grid,
	#description .app-grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.75rem;
		margin: 0.85rem 0 1.1rem;
	}

	#description .pipeline-card,
	#description .app-card {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		padding: 0.75rem 0.85rem;
		border-radius: 0.55rem;
		border: 1px solid theme('colors.gray.200');
		background: rgba(255, 255, 255, 0.9);
		box-shadow: 0 4px 14px rgba(15, 23, 42, 0.03);
	}

	#description .pipeline-card:nth-child(1) {
		border-top: 3px solid theme('colors.blue.400');
	}
	#description .pipeline-card:nth-child(2) {
		border-top: 3px solid theme('colors.purple.400');
	}
	#description .pipeline-card:nth-child(3) {
		border-top: 3px solid theme('colors.emerald.400');
	}
	#description .pipeline-card:nth-child(4) {
		border-top: 3px solid theme('colors.amber.400');
	}

	#description .app-card {
		border-top: 3px solid rgba(124, 58, 237, 0.32);
	}
	#description .app-card:last-child {
		grid-column: 1 / -1;
	}

	#description .pipeline-card .pc-step,
	#description .app-card .pc-step {
		font-size: 0.68rem;
		font-weight: 700;
		letter-spacing: 0.04em;
		color: theme('colors.blue.600');
	}

	#description .app-card .pc-step {
		color: theme('colors.purple.600');
	}

	#description .pipeline-card .pc-title,
	#description .app-card .pc-title {
		font-size: 0.94rem;
		font-weight: 600;
		line-height: 1.35;
		color: theme('colors.gray.800');
	}

	#description .pipeline-card p,
	#description .app-card p {
		margin: 0;
		font-size: 0.82rem;
		line-height: 1.65;
		color: theme('colors.gray.600');
	}

	#description .pipeline-card .pc-meta,
	#description .app-card .pc-meta {
		margin-top: auto;
		padding-top: 0.45rem;
		border-top: 1px dashed theme('colors.gray.200');
		font-size: 0.7rem;
		line-height: 1.5;
		color: theme('colors.gray.400');
	}

	@media (max-width: 720px) {
		#description .pipeline-grid,
		#description .app-grid {
			grid-template-columns: 1fr;
		}
		#description .app-card:last-child {
			grid-column: auto;
		}
	}
</style>
