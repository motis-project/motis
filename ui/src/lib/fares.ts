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

export const missingLabel = (missing: string[]): string =>
	missing.length > 1
		? `${missing[0]} ${t.andMore.replace('{n}', String(missing.length - 1))}`
		: missing[0];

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

export const applies = (q: FareProduct, { riderCategoryName, mediaNames }: Profile): boolean =>
	(riderCategoryName === undefined ||
		!q.riderCategory ||
		q.riderCategory.riderCategoryName === riderCategoryName) &&
	(mediaNames === undefined ||
		!q.media ||
		q.media.fareMediaType === 'NONE' ||
		mediaNames.includes(mediaName(q.media)));

export const filterProducts = (products: FareProduct[], profile: Profile): FareProduct[] => {
	const { mediaNames } = profile;
	const ok = products.filter((q) => applies(q, profile));
	const allowed = ok.filter(
		(q) =>
			!q.media ||
			q.media.fareMediaType !== 'NONE' ||
			mediaNames === undefined ||
			mediaNames.includes(mediaName(q.media))
	);
	return ok.filter(
		(q) => allowed.includes(q) || !allowed.some((a) => a.id === q.id && a.amount <= q.amount)
	);
};

export const fareLegAgencies = (it: Itinerary, feed: number): string[] => {
	const out: string[] = [];
	for (const l of it.legs) {
		if (l.feedFaresIndex === feed && l.feedFareLegIndex !== undefined) {
			out[l.feedFareLegIndex] ||= legAgency(l);
		}
	}
	return out;
};
