import { expect, test, type Page } from '@playwright/test';
import { setupMocks } from './mocks';

const openAdvancedOptions = async (page: Page) =>
	page.getByRole('button', { name: 'Options', exact: true }).first().click();

test('minimize toggles are on by default and stay off after a reload', async ({ page }) => {
	const planQueries = await setupMocks(page);

	await page.goto('/?fromPlace=48.1,11.5&toPlace=48.2,11.6&language=en');
	await expect.poll(() => planQueries.at(-1)?.get('minimizeNonTransit')).toBe('true');
	expect(planQueries.at(-1)?.get('minimizeModeSwitches')).toBe('true');
	// Both are off by default in the API: the page URL has to contain them, so
	// that it gives the same result when it's used as an API request.
	await expect(page).toHaveURL(/minimizeNonTransit=true/);
	await expect(page).toHaveURL(/minimizeModeSwitches=true/);

	const nonTransit = page.getByRole('switch', { name: 'Minimize walking, cycling, etc.' });
	const modeSwitches = page.getByRole('switch', { name: 'Minimize mode switches' });

	await openAdvancedOptions(page);
	await expect(nonTransit).toBeChecked();
	await expect(modeSwitches).toBeChecked();
	await nonTransit.click();
	await page.keyboard.press('Escape');

	await expect.poll(() => planQueries.at(-1)?.has('minimizeNonTransit')).toBe(false);
	await expect(page).toHaveURL(/minimizeNonTransit=false/);

	await page.reload();
	await openAdvancedOptions(page);
	await expect(nonTransit).not.toBeChecked();
	await expect(modeSwitches).toBeChecked();
});

test('minimize options are disabled while a via stop is selected', async ({ page }) => {
	await setupMocks(page);

	await page.goto('/?via=test_A&viaLabel0=A&viaMinimumStay=0&language=en');
	await openAdvancedOptions(page);

	const controls = [
		page.getByRole('switch', { name: 'Minimize walking, cycling, etc.' }),
		page.getByRole('switch', { name: 'Minimize mode switches' }),
		page.getByRole('button', { name: 'Avoid if possible' })
	];
	for (const control of controls) {
		await expect(control).toBeDisabled();
	}

	await page.getByRole('button', { name: 'Remove via stop' }).click();
	for (const control of controls) {
		await expect(control).toBeEnabled();
	}
});
