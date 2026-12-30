import { expect, test } from '@playwright/test';
import polyline from '@mapbox/polyline';

// Stop and trip names come from the feeds, i.e. they are untrusted input.
// Scenario: a real-time train that is exactly at the map center right now
// (departed one hour ago, arrives in one hour, straight line through the
// center). All names contain an <img> whose onerror handler sets window.xss.
test('names in the trip popup are shown as text and never run as HTML', async ({ page }) => {
	const lat = 48.137154;
	const lon = 11.576124;
	const html = (name: string) => `<img src="x" onerror="window.xss = true">${name}`;

	await page.route('**/api/v1/map/initial', (route) =>
		route.fulfill({
			json: {
				lat,
				lon,
				zoom: 12,
				serverConfig: {
					maxOneToAllTravelTimeLimit: 120,
					maxPrePostTransitTimeLimit: 7200,
					maxDirectTimeLimit: 7200
				}
			}
		})
	);
	await page.route('**/map/trips**', (route) => {
		const precision = Number(new URL(route.request().url()).searchParams.get('precision') ?? 5);
		const departure = new Date(Date.now() - 3600_000).toISOString();
		const arrival = new Date(Date.now() + 3600_000).toISOString();
		return route.fulfill({
			json: [
				{
					trips: [{ tripId: 'trip', displayName: html('ICE 1') }],
					mode: 'HIGHSPEED_RAIL',
					distance: 20_000,
					from: { name: html('Origin'), lat: lat - 0.1, lon, level: 0, tz: 'Europe/Berlin' },
					to: { name: html('Destination'), lat: lat + 0.1, lon, level: 0, tz: 'Europe/Berlin' },
					departure,
					arrival,
					scheduledDeparture: departure,
					scheduledArrival: arrival,
					realTime: true,
					polyline: polyline.encode(
						[
							[lat - 0.1, lon],
							[lat + 0.1, lon]
						],
						precision
					)
				}
			]
		});
	});

	await page.goto('/?language=en');
	await page.locator('button[aria-haspopup="listbox"]', { hasText: 'Stops' }).click();
	await page.getByRole('option', { name: 'Timetable: Delays' }).click();

	// The popup needs two hover events: the first one requests the metadata of
	// the vehicle from the worker, the next one shows it.
	const map = page.getByRole('region', { name: 'Map' });
	const popup = page.locator('.maplibregl-popup-content');
	await expect(async () => {
		const box = (await map.boundingBox())!;
		const x = box.x + box.width / 2;
		const y = box.y + box.height / 2;
		await page.mouse.move(x + 1, y);
		await page.mouse.move(x, y);
		await expect(popup).toBeVisible({ timeout: 200 });
	}).toPass({ timeout: 15_000 });

	// All three names are visible exactly as they are in the feed ...
	await expect(popup).toContainText(html('ICE 1'));
	await expect(popup).toContainText(html('Origin'));
	await expect(popup).toContainText(html('Destination'));
	// ... no element was created from them and no script ran.
	await expect(popup.locator('img')).toHaveCount(0);
	expect(await page.evaluate(() => 'xss' in window)).toBe(false);
});
