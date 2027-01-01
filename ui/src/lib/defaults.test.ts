import { describe, expect, test } from 'vitest';
import { stripDefaults } from './defaults';

describe('stripDefaults', () => {
	test('keeps the default isochrone max travel time', () => {
		const request = new Request(
			'https://example.test/api/v6/one-to-all?maxTravelTime=90&arriveBy=false&one=1%2C2'
		);

		const result = stripDefaults(request, { url: '/api/v6/one-to-all' });
		const params = new URL(result.url).searchParams;

		expect(params.get('maxTravelTime')).toBe('90');
		expect(params.has('arriveBy')).toBe(false);
		expect(params.get('one')).toBe('1,2');
	});
});
