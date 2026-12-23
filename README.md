# Qwen Transformer 本地交互式大模型可视化

在浏览器里本地运行 **Qwen2.5-0.5B-Instruct**，实时观察一个大语言模型从分词、嵌入、注意力、多层感知机到输出概率的完整计算过程，并配套中文图解文章、交互实验与分步教材。

本项目基于原版 [Transformer 解释器](https://github.com/poloclub/transformer-explainer)（MIT 许可证）改造：重构为本地 **ONNX Runtime Web + Qwen2.5-0.5B-Instruct（INT8 量化）** 推理版本，并补充了面向中文读者的图解内容与互动实验。

![Qwen Transformer 界面截图](static/preview/screenshot.png)

## 主要特性

- **真实模型本地推理**：使用 Qwen2.5-0.5B-Instruct 的 INT8 量化 ONNX 模型，通过 ONNX Runtime Web（WebAssembly）在浏览器本地运行，无需后端服务。
- **完整流程可视化**：展示分词与词元编号、896 维词元嵌入、24 层 Transformer 模块（14 个查询头、2 组键值头的分组查询注意力，SwiGLU 结构的门控多层感知机，均方根归一化与残差连接）、输出逻辑值、Softmax 概率。
- **注意力中间张量**：可展开查看每个注意力头的查询与键点积、缩放与因果掩码、Softmax 概率矩阵，并支持切换注意力层与注意力头。
- **采样参数实验**：支持调整温度、切换 Top-k / Top-p 采样，实时观察概率分布变化。
- **中文图解文章**：讲解从循环神经网络到 Transformer 的动机、嵌入与位置编码、多头注意力、多层感知机、输出概率、均方根归一化、Dropout、残差连接、可解释性与大模型应用，并对照 GPT-3、Llama 3、Qwen2.5、DeepSeek-V3 等主流架构。
- **互动实验**：内置循环神经网络与 Transformer 对比、迷你多头注意力手算、嵌入与 RoPE、模块数据流、SwiGLU、RMSNorm、采样等多个可交互实验。
- **分步教材与权重弹窗**：内置教材页可逐步高亮并解释当前模块；查询键值、注意力、多层感知机、输出层等权重矩阵均可展开查看。
- **模型缓存**：首次加载后模型文件会缓存到浏览器缓存（`onnx-model-cache-qwen-v1`），后续打开无需重复下载。
- **加载期间演示数据**：模型加载期间先用预计算好的 `qwen0` 缓存数据展示完整界面，模型就绪后自动改为真实推理结果；移动端默认不加载完整的 ONNX 模型。

## 快速开始

### 环境要求

- Node.js >= 20
- npm >= 10

### 安装与启动

```bash
npm install
# 准备本地模型权重（见下一节）
npm run dev
```

打开浏览器访问终端提示的本地地址（默认 `http://localhost:5173`）。

### 准备模型权重

仓库不包含约 488 MB 的 ONNX 模型权重（已在 `.gitignore` 中忽略），需要按以下步骤在本地生成：

1. 下载 Qwen2.5-0.5B-Instruct INT8 基础 ONNX 模型（默认使用 `hf-mirror.com` 并发断点下载）：

```bash
bash scripts/download_qwen_model.sh
```

如需改用其他镜像或地址，可覆盖环境变量：

```bash
MODEL_URL="<model_quantized.onnx 下载地址>" bash scripts/download_qwen_model.sh
```

下载结果默认位于 `scripts/model/onnx-community/Qwen2.5-0.5B-Instruct/onnx/model_quantized.onnx`。

2. 为基础模型补充可视化所需的中间输出（每个注意力层的 `layer_i_attn`、`layer_i_attn_masked`、`layer_i_attn_softmax`，以及末位 logits 输出 `linear_output`）：

```bash
pip install onnx numpy
python scripts/export_qwen_vis.py
```

脚本默认读取上面的下载结果，并输出到：

```text
static/model-qwen/qwen2.5-0.5b-instruct-vis-int8.onnx
```

也可以显式指定路径：

```bash
python scripts/export_qwen_vis.py --src "<基础模型路径>" --dst "<可视化模型路径>"
```

3. 分词器文件已随仓库保存在 `static/model-qwen/qwen2.5-0.5b-instruct/`，运行时通过 `@xenova/transformers` 从本地加载，不访问远程模型。

4. （可选）重新生成模型加载期间的演示数据 `src/constants/examples/qwen0.js`：

```bash
npm install --no-save onnxruntime-node@1.23.0
node scripts/make_cached_example.mjs
```

可通过 `VIS_MODEL`、`OUT_JS` 环境变量覆盖输入模型与输出 JS 路径。

### 构建与部署

```bash
npm run build      # 生成静态站点到 build/
npm run preview    # 本地预览构建结果
```

部署到子路径（例如 GitHub Pages 的 `/transformer-explainer`）时设置 `BASE_PATH`：

```bash
BASE_PATH=/transformer-explainer npm run build
BASE_PATH=/transformer-explainer npm run deploy
```

站点使用 `@sveltejs/adapter-static` 预渲染首页到静态文件。

## 使用说明

1. 在顶部输入中文文本，或从“示例”下拉框选择内置问题，点击生成按钮。
2. 点击图中的嵌入、查询键值、注意力、多层感知机、概率等模块或标题即可展开详细视图；展开后可查看矩阵、权重计算过程与当前层的中间结果。
3. 使用 Transformer 模块编号与注意力头编号的左右箭头切换不同层和注意力头。
4. 展开“概率”区域后，可拖动温度滑块、切换 Top-k / Top-p 采样策略，实时查看概率分布与采样结果。
5. 点击右下角书本按钮或带下划线的术语打开中文教材，按步骤高亮对应界面元素；正文文章位于页面下方，包含多个互动实验。

## 项目结构

```text
.
├── scripts/                         # Qwen 模型准备脚本
│   ├── download_qwen_model.sh       # 并发下载基础 INT8 ONNX 模型
│   ├── export_qwen_vis.py           # 补充可视化中间输出
│   └── make_cached_example.mjs      # 重新生成 qwen0 演示缓存
├── src/
│   ├── app.html                     # 中文页面元信息
│   ├── routes/
│   │   ├── +layout.svelte           # 顶栏、文章、加载状态与滚动控制
│   │   └── +page.svelte             # 加载分词器与 ONNX 模型、订阅输入
│   ├── store/index.ts               # 全局状态、Qwen 模型元数据
│   ├── utils/
│   │   ├── data.ts                  # Qwen ONNX 推理、注意力张量整形与采样
│   │   ├── fetchModel.js            # 模型下载进度与浏览器缓存
│   │   ├── tokenizer.ts             # 本地 Qwen 分词器加载
│   │   └── textbookPages.ts         # 分步教材内容与高亮控制
│   ├── components/
│   │   ├── Embedding.svelte         # 嵌入可视化
│   │   ├── QKV.svelte               # 查询、键、值投影可视化
│   │   ├── Attention.svelte         # 多头注意力与分组查询注意力
│   │   ├── AttentionMatrix.svelte   # 点积、掩码与 Softmax 矩阵
│   │   ├── Mlp.svelte               # SwiGLU 门控多层感知机可视化
│   │   ├── LinearSoftmax.svelte     # 逻辑值、概率与采样
│   │   ├── popovers/                # 权重矩阵与采样细节弹窗
│   │   ├── textbook/                # 教材卡片与导航
│   │   └── article/                 # 中文图解文章与互动实验
│   ├── constants/examples/qwen0.js  # 预计算的 Qwen 演示数据
│   └── styles/                      # 全局样式与 SCSS 变量
├── static/
│   ├── model-qwen/                  # Qwen 分词器与本地 ONNX 权重（权重被忽略）
│   ├── onnxruntime/                 # 本地 ONNX Runtime Web WASM 文件
│   └── article_assets/              # 文章配图
```

## 推理与可视化流程

1. **分词**：`src/utils/tokenizer.ts` 使用本地 `qwen2.5-0.5b-instruct` 分词器把输入文本编码为词元编号。
2. **推理**：`src/utils/data.ts` 构造 `input_ids`、`attention_mask`、`position_ids` 以及 24 层空的 `past_key_values.{i}.{key,value}` 输入，调用本地 ONNX 会话。
3. **输出映射**：模型返回 `linear_output`（形状为 `[1, 1, 151936]` 的输出逻辑值）以及每层 14 个头的 `layer_i_attn`、`layer_i_attn_masked`、`layer_i_attn_softmax`，映射为界面使用的 `block_{i}_attn_head_{j}_attn` 等结构。
4. **采样与展示**：根据温度对输出逻辑值缩放并执行 Top-k / Top-p Softmax 采样，随后触发可视化动画更新。
5. **模型加载与缓存**：`src/utils/fetchModel.js` 以流式方式读取模型并向进度条报告百分比，同时写入浏览器缓存；旧版本缓存会在加载时自动清理。

当前模型固定为 Qwen2.5-0.5B-Instruct，参数配置位于 `src/store/index.ts` 的 `modelMeta`：24 层、14 个查询头、2 组键值头、隐藏维度 896、SwiGLU 中间维度 4864、词表大小 151936。

## 已知限制

- 首次打开需下载约 488 MB 的 ONNX 模型并缓存，加载与 WebAssembly 推理耗时取决于设备性能。
- 移动端默认不加载完整的 ONNX 模型，直接使用预计算示例展示界面与流程。
- 模型为小体积量化模型，生成质量与完整精度的大模型存在差距，主要用于教学与原理观察。
- 目前只配置了 Qwen2.5-0.5B-Instruct 一套模型元数据与导出脚本。

## 致谢与来源

原版 [Transformer 解释器](https://github.com/poloclub/transformer-explainer) 由佐治亚理工学院 Polo Club 团队创建，原作者为：

Aeree Cho、Grace C. Kim、Alexander Karpekov、Alec Helbling、Zijie J. Wang、Seongmin Lee、Benjamin Hoover、Duen Horng Chau。

- 论文：[Transformer 解释器：文本生成模型的交互式学习](https://arxiv.org/abs/2408.04619)，IEEE VIS 2024 海报。
- 本项目的互动实验与部分手算教学方式参考了 Tom Yeh 的《AI by Hand》系列工作簿（MIT 许可证）。
- 当前版本的中文文章、Qwen2.5-0.5B-Instruct ONNX 本地推理与可视化适配为后续改造内容，原项目仍遵循 [MIT 许可证](LICENSE)。

## 许可证

MIT 许可证，详见 [LICENSE](LICENSE)。
