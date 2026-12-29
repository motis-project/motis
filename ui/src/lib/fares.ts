import type {
	FareMedia,
	FareProduct,
	FareProfile,
	FeedFares,
	Itinerary,
	Leg
} from '@motis-project/motis-client';
import { language, t } from '$lib/i18n/translation';

export const formatAmount = (amount: number, currency: string): string =>
	new Intl.NumberFormat(language, { style: 'currency', currency }).format(amount).replace('-', '−');

export const formatPrice = (amount: number, currency: string): string =>
	amount === 0 ? t.free : formatAmount(amount, currency);

export const formatSums = (
	parts: { amount: number | undefined; currency: string | undefined }[]
): string | undefined => {
	const sums = new Map<string, number>();
	for (const { amount, currency } of parts) {
		if (amount !== undefined && currency) {
			sums.set(currency, (sums.get(currency) ?? 0) + amount);
		}
	}
	return sums.size === 0
		? undefined
		: [...sums].map(([currency, amount]) => formatAmount(amount, currency)).join(' + ');
};

export const formatList = (items: string[]): string =>
	new Intl.ListFormat(language, { style: 'long', type: 'conjunction' }).format(items);

const getLegAgency = (l: Leg): string => l.agencyName ?? l.routeShortName ?? '';

export const hasLegsWithoutFares = (it: Itinerary): boolean =>
	it.legs.some((l) => l.tripId !== undefined && l.feedFaresIndex === undefined);

export const hasUnpricedFareLegs = (profile: FareProfile): boolean =>
	profile.fareLegProducts.some((fareLeg) => fareLeg.unpriced);

export const getProducts = (feedFares: FeedFares, productIndices: number[]): FareProduct[] =>
	productIndices.map((productIdx) => feedFares.products[productIdx]);

export const getMediaName = (m: FareMedia): string => m.fareMediaName ?? m.fareMediaType;

export const deduplicate = <T>(xs: T[], key: (x: T) => unknown = (x) => x): T[] =>
	xs.filter((x, i) => xs.findIndex((y) => key(y) === key(x)) === i);

export const getFeedFaresAgencies = (it: Itinerary, feedFaresIndex: number): string[] =>
	deduplicate(
		it.legs
			.filter((l) => l.feedFaresIndex === feedFaresIndex)
			.map(getLegAgency)
			.filter((x) => x)
	);
