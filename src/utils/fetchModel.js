const CACHE_PREFIX = 'onnx-model-cache';
const CACHE_NAME = `${CACHE_PREFIX}-qwen-v1`;

async function clearOldCaches() {
	if (typeof caches === 'undefined') return;
	const cacheNames = await caches.keys();
	await Promise.all(
		cacheNames.map((name) => {
			if (name !== CACHE_NAME && name.startsWith(CACHE_PREFIX)) {
				console.log(`Deleting old cache: ${name}`);
				return caches.delete(name);
			}
		})
	);
}

/**
 * @param {string} url
 * @param {(progress: number) => void} [onProgress]
 */
export async function fetchModelFile(url, onProgress) {
	await clearOldCaches();

	const cache = await caches.open(CACHE_NAME);
	const cached = await cache.match(url);
	if (cached) {
		onProgress?.(1);
		return { hasCache: true, buffer: await cached.arrayBuffer() };
	}

	const response = await fetch(url);
	if (!response.ok) {
		throw new Error(`Failed to fetch ${url}: ${response.status}`);
	}

	const total = Number(response.headers.get('content-length')) || 0;
	const cachePromise = cache
		.put(url, response.clone())
		.catch((e) => console.warn('Model cache write failed:', e));

	const reader = response.body?.getReader();
	let buffer;
	if (reader && total > 0) {
		buffer = new Uint8Array(total);
		let loaded = 0;
		while (loaded < total) {
			const { done, value } = await reader.read();
			if (done) break;
			const remain = total - loaded;
			if (value.byteLength > remain) {
				buffer.set(value.subarray(0, remain), loaded);
				loaded = total;
				break;
			}
			buffer.set(value, loaded);
			loaded += value.byteLength;
			onProgress?.(loaded / total);
		}
		if (loaded !== total) {
			throw new Error(`Incomplete model download: ${loaded}/${total}`);
		}
	} else {
		const arrayBuffer = await response.arrayBuffer();
		buffer = new Uint8Array(arrayBuffer);
		onProgress?.(1);
	}

	await cachePromise;
	return { hasCache: false, buffer: buffer.buffer };
}
