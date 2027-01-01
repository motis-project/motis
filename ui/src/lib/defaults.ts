import { defaultsByPath, planDefaults, type PedestrianProfile } from '@motis-project/motis-client';

export const defaultQuery = {
	...planDefaults,
	isochronesOpacity: 600
};

export const defaultPedestrianSpeed = (profile: PedestrianProfile) =>
	profile === 'WHEELCHAIR' ? 0.8 : 1.2;

const specDefaults: Record<string, unknown> = Object.assign({}, ...Object.values(defaultsByPath), {
	// on by default in the UI, not in the API
	minimizeNonTransit: true,
	minimizeModeSwitches: true
});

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
			const required = options.url === '/api/v6/one-to-all' && key === 'maxTravelTime';
			return required || !(key in defaults) || value !== serialize(defaults[key]);
		})
		.join('&');
	return new Request(url, request);
};
