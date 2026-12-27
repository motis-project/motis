import { Banknote, CreditCard, Nfc, Smartphone, Ticket } from '@lucide/svelte';
import type {
	FareMedia,
	FareOption,
	FareProduct,
	FareProfile,
	FeedFares,
	FeedFareTransfer,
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

export const defaultFare = (it: Itinerary): string | undefined => {
	const defaults = (it.feedFares ?? []).map((s) => s.options[0].profiles[0]);
	const sum = defaults.some((p) => p.totalAmount === undefined)
		? undefined
		: formatSums(defaults.map((p) => ({ amount: p.totalAmount, currency: p.currency })));
	if (sum === undefined) {
		return undefined;
	}
	const missing = unique(
		[
			...defaults.flatMap((p, i) => p.unpricedFareLegs.map((x) => fareLegAgencies(it, i)[x])),
			...agenciesWithoutFares(it)
		].filter((x) => x)
	);
	return missing.length === 0 ? sum : `${sum} + ${missingLabel(missing)}`;
};

export const mediaIcon = (m: FareMedia) => {
	switch (m.fareMediaType) {
		case 'TRANSIT_CARD':
			return CreditCard;
		case 'CONTACTLESS_EMV':
			return Nfc;
		case 'MOBILE_APP':
			return Smartphone;
		case 'PAPER_TICKET':
			return Ticket;
		default:
			return Banknote;
	}
};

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

export type FareLeg = {
	option: FareOption;
	transfer: FeedFareTransfer;
	feed: number;
	index: number;
	position: number;
};

export const fareLegOf = (option: FareOption, feed: number, index: number): FareLeg | undefined => {
	const transfer = option.fareTransfers.find((t) => t.effectiveFareLegIndices.includes(index));
	const position = transfer?.effectiveFareLegIndices.indexOf(index) ?? -1;
	return transfer && { option, transfer, feed, index, position };
};

export const legProducts = (option: FareOption, index: number): FareProduct[] =>
	option.effectiveFareLegProducts[index].flat();

const usedMedia = (p: FareProfile): { media: FareMedia[]; extra: FareMedia[] } => {
	const own = p.media;
	if (!own) {
		return { media: [], extra: [] };
	}
	const used = p.usedMedia;
	const extra = used.filter((m) => mediaName(m) !== mediaName(own));
	return extra.length < used.length || extra.length === 0
		? { media: [own], extra }
		: { media: extra, extra: [] };
};

export const riderCategoryNamesOf = (
	s: FeedFares
): { names: string[]; initial: string | undefined } => {
	const option = s.options[0];
	const products = [
		...option.effectiveFareLegProducts.flat(2),
		...option.fareTransfers.flatMap((t) => t.transferProducts.flat())
	];
	const all = [...products, ...s.options.flatMap((o) => o.profiles)].flatMap(
		(x) => x.riderCategory ?? []
	);
	const names = unique(all.map((c) => c.riderCategoryName));
	const initial = all.find((c) => c.isDefaultFareCategory)?.riderCategoryName ?? names[0];
	return { names, initial };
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

export type FareLine = {
	option: number;
	media: FareMedia[];
	extra: FareMedia[];
	amount: number;
	currency: string;
	missing: string[];
	covered: string[];
};

export const fareLines = (
	it: Itinerary,
	feed: number,
	riderCategoryName: string | undefined,
	defaultRiderCategoryName: string | undefined
): FareLine[] => {
	const agencies = fareLegAgencies(it, feed);
	const lines: FareLine[] = [];
	(it.feedFares?.[feed]?.options ?? []).forEach((o, i) => {
		const profiles = o.profiles.filter(
			(p) => (p.riderCategory?.riderCategoryName ?? defaultRiderCategoryName) === riderCategoryName
		);
		for (const p of profiles.filter((p) => p.media || p.riderCategory || profiles.length === 1)) {
			if (p.currency === undefined || p.totalAmount === undefined) {
				continue;
			}
			const missingLegs = p.unpricedFareLegs;
			const missing = unique(missingLegs.map((x) => agencies[x]).filter((x) => x));
			const covered = unique(agencies.filter((x, j) => x && !missingLegs.includes(j)));
			const { media, extra } = usedMedia(p);
			const key = (media: FareMedia[]) => media.map(mediaName).join();
			let line = lines.find(
				(l) =>
					l.option === i &&
					l.amount === p.totalAmount &&
					l.currency === p.currency &&
					l.missing.join() === missing.join() &&
					key(l.extra) === key(extra)
			);
			if (!line) {
				line = {
					option: i,
					media: [],
					extra,
					amount: p.totalAmount,
					currency: p.currency,
					missing,
					covered
				};
				lines.push(line);
			}
			line.media = unique([...line.media, ...media], mediaName);
		}
	});
	const incomplete = (l: FareLine) => (l.missing.length > 0 ? 1 : 0);
	return lines.sort((a, b) => incomplete(a) - incomplete(b) || a.amount - b.amount);
};

export type FareOptionsBlock = {
	title: string | undefined;
	lines: FareLine[];
	selected: number;
	riderCategoryName: string | undefined;
	riderCategoryNames: string[];
};
