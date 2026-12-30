import { describe, expect, it } from 'vitest';
import { safeUrl } from './safeUrl';

// URLs from the feeds (agency, route, tickets, rentals, ...) end up in `href`.
describe('safeUrl', () => {
	// Web links are returned exactly as they are in the feed. This includes URLs
	// without a scheme: the browser resolves them relative to the UI (http/https).
	it.each([
		'https://example.com/tickets?a=1#b',
		'http://example.com',
		'HTTPS://EXAMPLE.COM',
		'//example.com/x',
		'www.example.com',
		'/api/v1/license'
	])('keeps %s', (url) => {
		expect(safeUrl(url)).toBe(url);
	});

	// Everything that is not http(s) is dropped. The browser ignores case, leading
	// white space and tabs / line breaks within the scheme, so these variants
	// would run as a script, too.
	it.each([
		'javascript:alert(1)',
		'JavaScript:alert(1)',
		'  javascript:alert(1)',
		'java\tscript:alert(1)',
		'java\nscript:alert(1)',
		'\u0001javascript:alert(1)',
		'data:text/html,<script>alert(1)</script>',
		'vbscript:msgbox(1)',
		'https://'
	])('drops %j', (url) => {
		expect(safeUrl(url)).toBeUndefined();
	});

	// Optional fields that are missing in the response: no link.
	it('drops missing URLs', () => {
		expect(safeUrl(undefined)).toBeUndefined();
		expect(safeUrl('')).toBeUndefined();
	});
});
