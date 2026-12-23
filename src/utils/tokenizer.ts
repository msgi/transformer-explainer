import { AutoTokenizer, env, PreTrainedTokenizer } from '@xenova/transformers';
import { base } from '$app/paths';

export const TOKENIZER_ID = 'qwen2.5-0.5b-instruct';

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = `${base}/model-qwen/`;

let tokenizer: PreTrainedTokenizer | null = null;
let pending: Promise<PreTrainedTokenizer> | null = null;

export const loadTokenizer = async () => {
	if (tokenizer) return tokenizer;
	if (!pending) pending = AutoTokenizer.from_pretrained(TOKENIZER_ID);
	tokenizer = await pending;
	return tokenizer;
};

export const countTokens = (text: string) => {
	const trimmed = text.trim();
	if (!trimmed) return 0;
	if (!tokenizer) return trimmed.length;
	return Array.from(tokenizer.encode(trimmed), Number).length;
};
