import type { Page } from '@playwright/test';

export const setupMocks = async (page: Page) => {
	const planQueries: URLSearchParams[] = [];

	await page.route('**/api/v1/map/initial', (route) =>
		route.fulfill({
			json: {
				lat: 48.137154,
				lon: 11.576124,
				zoom: 12,
				serverConfig: {
					hasElevation: false,
					hasRoutedTransfers: true,
					hasStreetRouting: true,
					shapesDebugEnabled: false,
					maxOneToAllTravelTimeLimit: 120,
					maxPrePostTransitTimeLimit: 7200,
					maxDirectTimeLimit: 7200
				}
			}
		})
	);
	await page.route(/\/api\/v\d+\/plan\?/, (route) => {
		planQueries.push(new URL(route.request().url()).searchParams);
		return route.fulfill({
			json: {
				requestParameters: {},
				debugOutput: {},
				from: { name: 'A', lat: 48.1, lon: 11.5, level: 0 },
				to: { name: 'B', lat: 48.2, lon: 11.6, level: 0 },
				direct: [],
				itineraries: [],
				previousPageCursor: '',
				nextPageCursor: ''
			}
		});
	});

	return planQueries;
};
