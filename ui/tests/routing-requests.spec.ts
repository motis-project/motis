import { expect, test, type Page } from '@playwright/test';

const setupInitial = async (page: Page) => {
	await page.route('**/api/v1/map/initial', (route) =>
		route.fulfill({
			json: {
				lat: 48.137154,
				lon: 11.576124,
				zoom: 12,
				serverConfig: {
					maxOneToAllTravelTimeLimit: 120,
					maxPrePostTransitTimeLimit: 7200,
					maxDirectTimeLimit: 7200
				}
			}
		})
	);
};

// One itinerary with a single leg "Bus <hour>", <hour>:00 - <hour>:30.
const itinerary = (hour: number) => {
	const at = (minute: number) => new Date(Date.UTC(2027, 0, 1, hour, minute)).toISOString();
	const place = (name: string, lat: number, lon: number) => ({
		name,
		lat,
		lon,
		level: 0,
		tz: 'UTC'
	});
	return {
		duration: 1800,
		startTime: at(0),
		endTime: at(30),
		transfers: 0,
		legs: [
			{
				mode: 'BUS',
				displayName: `Bus ${hour}`,
				from: { ...place('START', 48.13, 11.57), departure: at(0) },
				to: { ...place('END', 48.14, 11.58), arrival: at(30) },
				duration: 1800,
				startTime: at(0),
				endTime: at(30),
				scheduledStartTime: at(0),
				scheduledEndTime: at(30),
				realTime: false,
				scheduled: true,
				intermediateStops: [],
				legGeometry: { points: '', precision: 6, length: 0 }
			}
		]
	};
};

// The page cursors are the hours before and after the itinerary.
const response = (hour: number) => ({
	json: {
		direct: [],
		itineraries: [itinerary(hour)],
		previousPageCursor: `${hour - 1}`,
		nextPageCursor: `${hour + 1}`
	}
});

const url =
	'/?fromPlace=48.13,11.57&fromName=A&toPlace=48.14,11.58&toName=B&time=2027-01-01T10:00:00Z&language=en';

const buses = async (page: Page) =>
	(await page.getByText(/Bus \d+/).allInnerTexts()).map((x) => x.trim());

const select = async (page: Page, direction: 'Arrival' | 'Departure') => {
	const radio = page
		.getByRole('tabpanel', { name: 'Connections' })
		.getByRole('radio', { name: direction });
	await radio.press('Space');
	await expect(radio).toBeChecked();
};

test('routing errors show the server status and message', async ({ page }) => {
	await setupInitial(page);
	await page.route('**/api/v*/plan**', (route) =>
		route.fulfill({ status: 422, json: { error: 'Invalid query' } })
	);

	await page.goto(url);

	await expect(page.getByRole('heading', { name: '422 Request failed' })).toBeVisible();
	await expect(page.getByText('Invalid query', { exact: true })).toBeVisible();
});

test('routing network failures do not get an HTTP status', async ({ page }) => {
	await setupInitial(page);
	await page.route('**/api/v*/plan**', (route) => route.abort('failed'));

	await page.goto(url);

	await expect(page.getByRole('heading', { name: /^\s*Request failed$/ })).toBeVisible();
	await expect(page.getByText('Check your connection and reload the page.')).toBeVisible();
});

test('empty results do not show an HTTP status', async ({ page }) => {
	await setupInitial(page);
	await page.route('**/api/v*/plan**', (route) =>
		route.fulfill({
			json: { direct: [], itineraries: [], previousPageCursor: '', nextPageCursor: '' }
		})
	);

	await page.goto(url);

	await expect(page.getByRole('heading', { name: /^\s*No results$/ })).toBeVisible();
	await expect(page.getByText('No itineraries found.')).toBeVisible();
});

test('a failed page keeps the other pages and can be retried', async ({ page }) => {
	await setupInitial(page);
	const cursors: Array<string | null> = [];
	await page.route('**/api/v*/plan**', (route) => {
		const cursor = new URL(route.request().url()).searchParams.get('pageCursor');
		cursors.push(cursor);
		// The first request for the page after 10:00 fails.
		return cursor === '11' && cursors.filter((c) => c === '11').length === 1
			? route.fulfill({ status: 503, json: { error: 'Page failed' } })
			: route.fulfill(response(Number(cursor ?? 10)));
	});

	await page.goto(url);
	await expect.poll(() => buses(page)).toEqual(['Bus 10']);
	await page.getByRole('button', { name: 'earlier' }).click();
	await expect.poll(() => buses(page)).toEqual(['Bus 9', 'Bus 10']);
	await page.getByRole('button', { name: 'later' }).click();
	await expect(page.getByText('Page failed', { exact: true })).toBeVisible();
	expect(await buses(page)).toEqual(['Bus 9', 'Bus 10']);

	await page.getByRole('button', { name: 'later' }).click();
	await expect.poll(() => buses(page)).toEqual(['Bus 9', 'Bus 10', 'Bus 11']);
	await expect(page.getByText('Page failed', { exact: true })).not.toBeVisible();
	expect(cursors).toEqual([null, '9', '11', '11']);
});

test('a new search cancels the outdated search', async ({ page }) => {
	await setupInitial(page);
	const canceled: string[] = [];
	page.on('requestfailed', (request) => {
		if (request.url().includes('/plan')) canceled.push(request.url());
	});
	// Departure searches never finish, arrival searches return 12:00.
	await page.route('**/api/v*/plan**', async (route) => {
		if (route.request().url().includes('arriveBy=true')) await route.fulfill(response(12));
	});

	await page.goto(url);
	await select(page, 'Arrival');

	await expect.poll(() => buses(page)).toEqual(['Bus 12']);
	expect(canceled.length).toBeGreaterThan(0);
	expect(canceled.every((x) => !x.includes('arriveBy=true'))).toBe(true);
});

test('a new search cancels outdated earlier and later requests', async ({ page }) => {
	for (const button of ['earlier', 'later']) {
		await setupInitial(page);
		const canceled: Array<string | null> = [];
		page.on('requestfailed', (request) => {
			if (request.url().includes('/plan')) {
				canceled.push(new URL(request.url()).searchParams.get('pageCursor'));
			}
		});
		// Departure: 10:00, its earlier and later pages never finish. Arrival: 12:00.
		let pageRequests = 0;
		await page.route('**/api/v*/plan**', async (route) => {
			const params = new URL(route.request().url()).searchParams;
			if (params.has('pageCursor')) {
				pageRequests += 1;
				return;
			}
			await route.fulfill(response(params.get('arriveBy') === 'true' ? 12 : 10));
		});

		await page.goto(url);
		await expect.poll(() => buses(page)).toEqual(['Bus 10']);
		await page.getByRole('button', { name: button }).click();
		await expect.poll(() => pageRequests).toBe(1);
		await select(page, 'Arrival');

		await expect.poll(() => buses(page)).toEqual(['Bus 12']);
		await expect.poll(() => canceled).toEqual([button === 'earlier' ? '9' : '11']);
		await expect(page.getByRole('button', { name: button })).toBeEnabled();
		await page.unrouteAll({ behavior: 'ignoreErrors' });
		page.removeAllListeners('requestfailed');
	}
});
