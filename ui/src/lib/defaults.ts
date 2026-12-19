import { defaultsByPath, planDefaults } from '@motis-project/motis-client';

export const defaultQuery = {
	...planDefaults,
	maxTravelTime: 300 * 60,
	pedestrianSpeed: 1.2,
	isochronesOpacity: 600
};

const specDefaults: Record<string, unknown> = Object.assign({}, ...Object.values(defaultsByPath));

export const isSpecDefault = (key: string, value: unknown) =>
	key in specDefaults && JSON.stringify(value) === JSON.stringify(specDefaults[key]);

const serialize = (value: unknown) => (Array.isArray(value) ? value.join(',') : String(value));

export const stripDefaults = (request: Request, options: { url: string }) => {
	const defaults = defaultsByPath[options.url];
	const url = new URL(request.url);
	if (defaults === undefined || url.search === '') {
		return request;
	}
	url.search = url.search
		.slice(1)
		.split('&')
		.filter((pair) => {
			const [key, value = ''] = pair.split('=').map(decodeURIComponent);
			return !(key in defaults) || value !== serialize(defaults[key]);
		})
		.join('&');
	return new Request(url, request);
};
