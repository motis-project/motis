import { describe, expect, it } from 'vitest';
import type { Location } from '$lib/Location';
import { preprocessItinerary } from './preprocessItinerary';

const from: Location = { label: 'From' };
const to: Location = { label: 'To' };

describe('preprocessItinerary', () => {
	it('returns valid empty response data', () => {
		const data = { itineraries: [], direct: [] } as never;
		expect(preprocessItinerary(data, from, to)).toBe(data);
	});
});
