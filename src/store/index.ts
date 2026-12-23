import { writable, derived, readable } from 'svelte/store';
import * as ort from 'onnxruntime-web';
import tailwindConfig from '../../tailwind.config';
import resolveConfig from 'tailwindcss/resolveConfig';
import { qwen0 } from '~/constants/examples/qwen0';
import { textPages } from '~/utils/textbookPages';

const { theme } = resolveConfig(tailwindConfig);

export const attentionHeadIdxTemp = writable(0);
export const attentionHeadIdx = writable(0);
export const blockIdxTemp = writable(0);
export const blockIdx = writable(0);
export const isOnBlockTransition = writable(false);

export const isOnAnimation = writable(false);

// Textbook state management
export const textbookCurrentPage = writable<number>(0);
export const textbookPreviousPage = writable<number>(-1);
export const textbookCurrentPageId = writable<string>(textPages[0].id);
export const textbookPreviousPageId = writable<string>('');
export const isTextbookOpen = writable<boolean>(true);

// is transformer running?
export const isModelRunning = writable(false);
export const isFetchingModel = writable(true);
export const isLoaded = writable(false);
export const tokenizerReady = writable(false);
export const modelLoadProgress = writable<number>(0);

export const inputTextExample = [
	'今天天气很好，我们一起去',
	'人工智能正在改变我们的',
	'请用一句话解释什么是人工智能',
	'什么是 Transformer 的注意力机制？',
	'床前明月光，疑是地上霜'
];

const initialExIdx = 0;
export const selectedExampleIdx = writable<number>(initialExIdx);

export const modelSession = writable<ort.InferenceSession>();

// transformer model output
export const modelData = writable<ModelData>(qwen0 as unknown as ModelData);
export const predictedToken = writable<Probability>();
export const tokens = writable<string[]>(qwen0?.tokens);
export const tokenIds = writable<number[]>(qwen0?.tokenIds);

export const modelMetaMap: Record<string, ModelMetaData> = {
	qwen: {
		layer_num: 24,
		attention_head_num: 14,
		dimension: 896,
		intermediate_size: 4864,
		kv_head_num: 2,
		vocab_size: 151936,
		model_name: 'Qwen2.5-0.5B-Instruct'
	},
	gpt2: {
		layer_num: 12,
		attention_head_num: 12,
		dimension: 768,
		intermediate_size: 3072,
		kv_head_num: 12,
		vocab_size: 50257,
		chunkTotal: 63
	},
	'gpt2-medium': { layer_num: 24, attention_head_num: 16, dimension: 1024 },
	'gpt2-large': { layer_num: 36, attention_head_num: 20, dimension: 1280 }
};

// selected token vector
export const highlightedToken = writable<HighlightedToken>({
	index: null,
	value: null,
	fix: false
});

export const highlightedHead = writable<HighlightedToken>({
	index: null,
	value: null,
	fix: false
});

// expanded block
export const expandedBlock = writable<ExpandedBlock>({ id: null });
export const isExpandOrCollapseRunning = writable(false);

// user input text
export const inputText = writable(inputTextExample[initialExIdx]);
// export const tokens = derived(inputText, ($inputText) => $inputText.trim().split(' '));

// selected model and meta data
const initialSelectedModel = 'qwen';
export const selectedModel = writable(initialSelectedModel);
export const modelMeta = derived(selectedModel, ($selectedModel) => modelMetaMap[$selectedModel]);

// Temperature setting
export const initialtTemperature = 0.8;
export const temperature = writable(initialtTemperature);

// Sampling
export const sampling = writable<Sampling>({ type: 'top-k', value: 5 });

// Prediction visual
export const highlightedIndex = writable(null);
export const finalTokenIndex = writable(null);

// Visual element style
export const rootRem = 16;
export const minVectorHeight = 12;
export const maxVectorHeight = 30;
export const maxVectorScale = 3.4;

export const vectorHeight = writable(0);
export const headContentHeight = writable(0);
export const headGap = { x: 5, y: 8, scale: 0 };

export const isBoundingBoxActive = writable(false);

export const predictedColor = theme.colors.purple[600];

// Interactivity
export const hoveredPath = writable();
export const hoveredMatrixCell = writable({ row: null, col: null });
export const weightPopover = writable();
export const tooltip = writable();

// export const isMobile = readable(detectDevice());

// User identification
export const userId = writable<string | null>(null);

// function detectDevice() {
// 	const userAgent = navigator.userAgent.toLowerCase();
// 	return /android|iphone|ipad|ipod/i.test(userAgent);
// }

export const isMobile = readable(false, (set) => {
	if (typeof window !== 'undefined') {
		// Only run in browser environment
		const userAgent = navigator.userAgent.toLowerCase();
		set(/android|iphone|ipad|ipod/i.test(userAgent));
	}
	return () => {}; // Cleanup function
});
