import { expect, test, type Locator, type Page } from '@playwright/test';
import { setupMocks } from './mocks';

// All times below are wall-clock times in Berlin (CET, UTC+1 in December).
test.use({ timezoneId: 'Europe/Berlin' });

const searchUrl = '/?fromPlace=48.1,11.5&toPlace=48.2,11.6&language=en';
const urlParams = (page: Page) => new URL(page.url()).searchParams;

test('"Now" is the default: searches at the current time and keeps time out of the URL', async ({
	page
}) => {
	const planQueries = await setupMocks(page);

	// A link without a time selects "Now".
	await page.goto(searchUrl);
	await expect(page.getByRole('radio', { name: 'Now' })).toBeChecked();

	// The search runs as a departure search at the current minute ...
	await expect.poll(() => planQueries.length).toBeGreaterThan(0);
	const q = planQueries.at(-1)!;
	expect(q.get('arriveBy')).not.toBe('true');
	expect(Math.abs(Date.parse(q.get('time')!) - Date.now())).toBeLessThan(2 * 60 * 1000);

	// ... and the URL stays without a time, so a reload or a shared link means "now" again.
	expect(urlParams(page).has('time')).toBe(false);
	expect(urlParams(page).get('fromPlace')).toBe('48.1,11.5');
});

test('"Arrival" with a picked time goes into the query and the URL and survives a reload', async ({
	page
}) => {
	const planQueries = await setupMocks(page);
	await page.goto(searchUrl);
	await expect.poll(() => planQueries.length).toBeGreaterThan(0);

	// Switching from "Now" to "Arrival" shows the date/time input of the arrival segment
	// (labelled "Arrival: <time>"; the other tabs have date inputs of their own).
	await page.getByRole('radio', { name: 'Arrival' }).click();
	await expect(page.getByRole('radio', { name: 'Arrival' })).toBeChecked();
	const input = page.getByLabel(/^Arrival: /);
	await expect(input).toHaveCount(1);

	// Picking 25.12.2026 08:30 Berlin time = 07:30 UTC.
	await input.fill('2026-12-25T08:30');
	await expect.poll(() => planQueries.at(-1)?.get('time')).toBe('2026-12-25T07:30:00.000Z');
	expect(planQueries.at(-1)?.get('arriveBy')).toBe('true');

	// The segment shows the picked time (en: MM/DD/YY, 24 h).
	await expect(page.getByRole('radio', { name: 'Arrival' })).toContainText('12/25/26, 08:30');

	// Time and arriveBy are in the URL now ...
	await expect.poll(() => urlParams(page).get('time')).toBe('2026-12-25T07:30:00.000Z');
	expect(urlParams(page).get('arriveBy')).toBe('true');

	// ... so a reload restores "Arrival" at 08:30.
	await page.reload();
	await expect(page.getByRole('radio', { name: 'Arrival' })).toBeChecked();
	await expect(page.getByRole('radio', { name: 'Arrival' })).toContainText('12/25/26, 08:30');

	// Back to "Now": departure search at the current time, time and arriveBy leave the URL.
	await page.getByRole('radio', { name: 'Now' }).click();
	await expect.poll(() => planQueries.at(-1)?.get('arriveBy')).not.toBe('true');
	expect(Math.abs(Date.parse(planQueries.at(-1)!.get('time')!) - Date.now())).toBeLessThan(
		2 * 60 * 1000
	);
	await expect.poll(() => urlParams(page).has('time')).toBe(false);
	expect(urlParams(page).has('arriveBy')).toBe(false);
	await expect(input).toHaveCount(0);
});

test('a link with a time opens as "Departure" at that time', async ({ page }) => {
	const planQueries = await setupMocks(page);

	// 07:30 UTC = 08:30 Berlin.
	await page.goto(`${searchUrl}&time=2026-12-25T07:30:00.000Z`);
	await expect(page.getByRole('radio', { name: 'Departure' })).toBeChecked();
	await expect(page.getByRole('radio', { name: 'Departure' })).toContainText('12/25/26, 08:30');

	// The search uses exactly that time as a departure time.
	await expect.poll(() => planQueries.at(-1)?.get('time')).toBe('2026-12-25T07:30:00.000Z');
	expect(planQueries.at(-1)?.get('arriveBy')).not.toBe('true');
});

test('the search button repeats an unchanged search', async ({ page }) => {
	const planQueries = await setupMocks(page);
	await page.goto(`${searchUrl}&time=2026-12-25T07:30:00.000Z`);
	await expect.poll(() => planQueries.length).toBeGreaterThan(0);
	const n = planQueries.length;

	// Nothing changed, so only the button can trigger another request, with the same time.
	await page.getByRole('button', { name: 'Search', exact: true }).click();
	await expect.poll(() => planQueries.length).toBe(n + 1);
	expect(planQueries[n].get('time')).toBe('2026-12-25T07:30:00.000Z');
});

test('on a phone the picked time fits into the segment, on one row with the buttons', async ({
	page
}) => {
	await setupMocks(page);
	// 360 px is the narrowest common phone width.
	await page.setViewportSize({ width: 360, height: 740 });

	// "Departure" at 08:30: the selected segment shows label and time (two lines on a phone).
	await page.goto(`${searchUrl}&time=2026-12-25T07:30:00.000Z`);
	const departure = page.getByRole('radio', { name: 'Departure' });
	await expect(departure).toBeChecked();
	await expect(departure).toContainText('Departure');
	await expect(departure).toContainText('12/25/26, 08:30');

	// The picker input sits on that segment, labelled with mode and time.
	const input = page.getByLabel(/^Departure: /);
	await expect(input).toHaveCount(1);
	await expect(input).toHaveAttribute('aria-label', 'Departure: 12/25/26, 08:30');
	await expect(input).toHaveValue('2026-12-25T08:30');

	// Nothing is cut off: neither the labels nor the time.
	const texts = page.locator('[role=tabpanel] [role=radio] span');
	await expect(texts).toHaveCount(4);
	for (const text of await texts.all()) {
		expect(await text.evaluate((e) => e.scrollWidth <= e.clientWidth)).toBe(true);
	}

	// In English the segments still fit next to options and search button: all on one row.
	const top = async (name: string) =>
		(await page.getByRole('button', { name, exact: true }).first().boundingBox())!.y;
	const segmentsTop = (await departure.boundingBox())!.y;
	expect(Math.abs((await top('Options')) - segmentsTop)).toBeLessThan(10);
	expect(Math.abs((await top('Search')) - segmentsTop)).toBeLessThan(10);
});

test('taps next to the selected segment reach their target even if the date input is wider (iOS)', async ({
	page
}) => {
	await setupMocks(page);
	await page.setViewportSize({ width: 360, height: 740 });
	await page.goto(`${searchUrl}&time=2026-12-25T07:30:00.000Z`);
	const input = page.getByLabel(/^Departure: /);
	await expect(input).toHaveCount(1);

	// iOS Safari ignores the width of datetime inputs and sizes them by their content.
	// Emulate that: the invisible input of the selected middle segment "Departure" gets
	// wider than the segment, reaching over "Arrival" and the buttons on its right.
	await input.evaluate((e) => (e.style.minWidth = '400px'));

	// A tap on the center of `at` lands on `target` (or inside it).
	const hits = async (at: Locator, target: Locator = at) => {
		const box = (await at.boundingBox())!;
		const center: [number, number] = [box.x + box.width / 2, box.y + box.height / 2];
		return target.evaluate((e, [x, y]) => e.contains(document.elementFromPoint(x, y)), center);
	};

	// Taps on "Arrival", the options button and the search button reach them, not the
	// invisible input (on iOS, the input would open the native date picker instead).
	expect(await hits(page.getByRole('radio', { name: 'Arrival' }))).toBe(true);
	expect(await hits(page.getByRole('button', { name: 'Options', exact: true }).first())).toBe(true);
	expect(await hits(page.getByRole('button', { name: 'Search', exact: true }))).toBe(true);

	// A tap on the "Departure" segment itself still lands on the input and opens the picker.
	expect(await hits(page.getByRole('radio', { name: 'Departure' }), input)).toBe(true);
});
