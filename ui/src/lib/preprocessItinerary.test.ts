import { describe, expect, it } from 'vitest';
import type { Location } from '$lib/Location';
import { preprocessItinerary } from './preprocessItinerary';

const from: Location = { label: 'From' };
const to: Location = { label: 'To' };

describe('preprocessItinerary', () => {
	it('throws the API error and status', () => {
		const process = preprocessItinerary(from, to);

		expect(() =>
			process({
				data: undefined,
				error: { error: 'request failed' },
				request: undefined,
				response: { status: 500 } as Response
			} as never)
		).toThrow(expect.objectContaining({ error: 'request failed', status: 500 }));
	});

	it('throws when response data is missing', () => {
		const process = preprocessItinerary(from, to);

		expect(() =>
			process({
				data: undefined,
				error: undefined,
				request: undefined,
				response: { status: 200 } as Response
			} as never)
		).toThrow(expect.objectContaining({ error: 'Missing response data', status: 500 }));
	});

	it('returns valid empty response data', () => {
		const process = preprocessItinerary(from, to);
		const data = {
			itineraries: [],
			direct: []
		};

		expect(
			process({
				data,
				error: undefined,
				request: {} as Request,
				response: { status: 200 } as Response
			} as never)
		).toBe(data);
	});
});
