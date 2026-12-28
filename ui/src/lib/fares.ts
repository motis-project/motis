import type {
	FareMedia,
	FareProduct,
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

export const formatUnpricedAgencies = (unpricedAgencies: string[]): string =>
	unpricedAgencies.length > 1
		? `${unpricedAgencies[0]} ${t.andMore.replace('{n}', String(unpricedAgencies.length - 1))}`
		: unpricedAgencies[0];

const getLegAgency = (l: Leg): string => l.agencyName ?? l.routeShortName ?? '';

export const getAgenciesWithoutFares = (it: Itinerary): string[] =>
	deduplicate(
		it.legs
			.filter((l) => l.tripId !== undefined && l.feedFaresIndex === undefined)
			.map(getLegAgency)
			.filter((x) => x)
	);

export const getProducts = (feedFares: FeedFares, productIndices: number[]): FareProduct[] =>
	productIndices.map((productIdx) => feedFares.products[productIdx]);

export const getMediaName = (m: FareMedia): string => m.fareMediaName ?? m.fareMediaType;

export const deduplicate = <T>(xs: T[], key: (x: T) => unknown = (x) => x): T[] =>
	xs.filter((x, i) => xs.findIndex((y) => key(y) === key(x)) === i);

export type ProductFilter = {
	riderCategoryName: string | undefined;
	mediaNames: string[] | undefined;
};

export const isApplicable = (
	product: FareProduct,
	{ riderCategoryName, mediaNames }: ProductFilter
): boolean =>
	(riderCategoryName === undefined ||
		!product.riderCategory ||
		product.riderCategory.riderCategoryName === riderCategoryName) &&
	(mediaNames === undefined ||
		!product.media ||
		product.media.fareMediaType === 'NONE' ||
		mediaNames.includes(getMediaName(product.media)));

export const filterProducts = (
	products: FareProduct[],
	productFilter: ProductFilter
): FareProduct[] => {
	const { mediaNames } = productFilter;
	const isOnSelectedMedia = (product: FareProduct) =>
		mediaNames === undefined || !product.media || mediaNames.includes(getMediaName(product.media));
	const applicable = products.filter((product) => isApplicable(product, productFilter));
	return applicable.filter(
		(product) =>
			isOnSelectedMedia(product) ||
			!applicable.some(
				(other) =>
					other.id === product.id && isOnSelectedMedia(other) && other.amount <= product.amount
			)
	);
};

export const getFareLegAgencies = (it: Itinerary, feedFaresIndex: number): string[] => {
	const agencies: string[] = [];
	for (const leg of it.legs) {
		if (leg.feedFaresIndex === feedFaresIndex && leg.feedFareLegIndex !== undefined) {
			agencies[leg.feedFareLegIndex] ||= getLegAgency(leg);
		}
	}
	return agencies;
};
