import { expect, test } from '@playwright/test';

test('initial HTTP errors show the server status and message', async ({ page }) => {
	await page.route('**/api/v1/map/initial', (route) =>
		route.fulfill({ status: 503, contentType: 'text/plain', body: 'Service unavailable' })
	);

	await page.goto('/?language=en');

	await expect(page.getByRole('alert')).toContainText('503');
	await expect(page.getByRole('alert')).toContainText('Service unavailable');
	await expect(page.getByRole('button', { name: 'Retry' })).toBeEnabled();
});

test('initial request can be retried', async ({ page }) => {
	let attempts = 0;
	await page.route('**/api/v1/map/initial', (route) => {
		attempts += 1;
		if (attempts < 3) return route.abort('failed');
		return route.fulfill({
			json: {
				lat: 48.137154,
				lon: 11.576124,
				zoom: 12,
				serverConfig: {
					hasRoutedTransfers: true,
					maxOneToAllTravelTimeLimit: 120,
					maxPrePostTransitTimeLimit: 7200,
					maxDirectTimeLimit: 7200
				}
			}
		});
	});

	await page.goto('/?language=en');
	const scale = page.locator('.maplibregl-ctrl-scale');
	await expect(scale).toBeVisible();
	const initialScale = await scale.innerText();
	await page.getByRole('region', { name: 'Map' }).hover();
	await page.mouse.wheel(0, 500);
	await expect(scale).not.toHaveText(initialScale);
	await page.evaluate(
		() =>
			new Promise<void>((resolve) => {
				let previous = '';
				let stableFrames = 0;
				const waitUntilStable = () => {
					const current = document.querySelector('.maplibregl-ctrl-scale')?.outerHTML ?? '';
					stableFrames = current === previous ? stableFrames + 1 : 0;
					previous = current;
					if (stableFrames >= 30) resolve();
					else requestAnimationFrame(waitUntilStable);
				};
				requestAnimationFrame(waitUntilStable);
			})
	);
	const movedScale = await scale.innerText();

	await page.getByRole('button', { name: 'Retry' }).click();
	await expect.poll(() => attempts).toBe(2);
	await expect(page.getByRole('alert')).toBeVisible();
	await expect(page.getByRole('button', { name: 'Retry' })).toBeEnabled();
	await page.getByRole('button', { name: 'Retry' }).click();
	await expect.poll(() => attempts).toBe(3);
	await expect(page.getByRole('alert')).not.toBeVisible();
	await expect(scale).toHaveText(movedScale);
	await page.getByRole('button', { name: 'Options', exact: true }).first().click();
	await expect(page.getByRole('switch', { name: 'Use routed transfers' })).toBeEnabled();
});
