import type { FareMedia, FareProduct, Itinerary, Leg } from '@motis-project/motis-client';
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

export const unpricedAgenciesLabel = (unpricedAgencies: string[]): string =>
	unpricedAgencies.length > 1
		? `${unpricedAgencies[0]} ${t.andMore.replace('{n}', String(unpricedAgencies.length - 1))}`
		: unpricedAgencies[0];

const legAgency = (l: Leg): string => l.agencyName ?? l.routeShortName ?? '';

export const agenciesWithoutFares = (it: Itinerary): string[] =>
	unique(
		it.legs
			.filter((l) => l.tripId !== undefined && l.feedFaresIndex === undefined)
			.map(legAgency)
			.filter((x) => x)
	);

export const mediaName = (m: FareMedia): string => m.fareMediaName ?? m.fareMediaType;

export const unique = <T>(xs: T[], key: (x: T) => unknown = (x) => x): T[] =>
	xs.filter((x, i) => xs.findIndex((y) => key(y) === key(x)) === i);

export type Profile = {
	riderCategoryName: string | undefined;
	mediaNames: string[] | undefined;
};

export const applies = (
	product: FareProduct,
	{ riderCategoryName, mediaNames }: Profile
): boolean =>
	(riderCategoryName === undefined ||
		!product.riderCategory ||
		product.riderCategory.riderCategoryName === riderCategoryName) &&
	(mediaNames === undefined ||
		!product.media ||
		product.media.fareMediaType === 'NONE' ||
		mediaNames.includes(mediaName(product.media)));

export const filterProducts = (products: FareProduct[], profile: Profile): FareProduct[] => {
	const { mediaNames } = profile;
	const applicable = products.filter((product) => applies(product, profile));
	const onSelectedMedia = applicable.filter(
		(product) =>
			!product.media ||
			product.media.fareMediaType !== 'NONE' ||
			mediaNames === undefined ||
			mediaNames.includes(mediaName(product.media))
	);
	return applicable.filter(
		(product) =>
			onSelectedMedia.includes(product) ||
			!onSelectedMedia.some((other) => other.id === product.id && other.amount <= product.amount)
	);
};

export const fareLegAgencies = (it: Itinerary, feedFaresIndex: number): string[] => {
	const agencies: string[] = [];
	for (const leg of it.legs) {
		if (leg.feedFaresIndex === feedFaresIndex && leg.feedFareLegIndex !== undefined) {
			agencies[leg.feedFareLegIndex] ||= legAgency(leg);
		}
	}
	return agencies;
};
