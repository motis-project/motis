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

test('isochrone HTTP errors show the server status and message', async ({ page }) => {
	await setupInitial(page);
	await page.route('**/api/v6/one-to-all**', (route) =>
		route.fulfill({
			status: 503,
			contentType: 'application/json',
			body: JSON.stringify({ error: 'Service unavailable' })
		})
	);

	await page.goto('/?one=48.137154,11.576124&oneName=Munich');

	await expect(page.getByRole('heading', { name: '503 Isochrones: Request failed' })).toBeVisible();
	await expect(page.getByText('Service unavailable', { exact: true })).toBeVisible();
});

test('isochrone network failures do not get an HTTP status', async ({ page }) => {
	await setupInitial(page);
	await page.route('**/api/v6/one-to-all**', (route) => route.abort('failed'));

	await page.goto('/?one=48.137154,11.576124&oneName=Munich');

	await expect(page.getByRole('heading', { name: 'Isochrones: Request failed' })).toBeVisible();
	await expect(page.getByText('Check your connection and reload the page.')).toBeVisible();
});

test('outdated isochrone requests are canceled', async ({ page }) => {
	await setupInitial(page);
	const routerErrors: string[] = [];
	page.on('console', (message) => {
		if (message.text().includes('Cannot call replaceState')) routerErrors.push(message.text());
	});
	let requests = 0;
	const releases: Array<() => void> = [];
	await page.route('**/api/v6/one-to-all**', async (route) => {
		requests += 1;
		if (requests <= 2) {
			await new Promise<void>((resolve) => releases.push(resolve));
			await route.fulfill({ status: 503, json: { error: 'Outdated request' } }).catch(() => {});
			return;
		}
		await route.fulfill({ status: 503, json: { error: 'Latest request' } });
	});

	await page.goto('/?one=48.137154,11.576124&oneName=Munich&language=en', {
		waitUntil: 'domcontentloaded'
	});
	await expect.poll(() => requests).toBe(1);
	const direction = page
		.getByRole('tabpanel', { name: 'Isochrones' })
		.getByRole('radio', { name: 'Arrival' });
	await direction.press('Space');
	await expect(direction).toBeChecked();
	await expect.poll(() => requests).toBe(2);
	await page.getByRole('radio', { name: 'Departure' }).press('Space');
	await expect.poll(() => requests).toBe(3);
	await expect(page.getByText('Latest request', { exact: true })).toBeVisible();

	for (const release of releases) release();
	await expect(page.getByText('Latest request', { exact: true })).toBeVisible();
	await expect(page.getByText('Outdated request', { exact: true })).not.toBeVisible();
	expect(routerErrors).toEqual([]);
});
