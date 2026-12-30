export const safeUrl = (url: string | undefined): string | undefined => {
	if (!url) {
		return undefined;
	}
	try {
		const { protocol } = new URL(url, 'https://localhost');
		return protocol === 'http:' || protocol === 'https:' ? url : undefined;
	} catch {
		return undefined;
	}
};
