import { Banknote, CreditCard, Nfc, Smartphone, Ticket } from '@lucide/svelte';
import type {
	FareMedia,
	FareOption,
	FareProduct,
	FareProfile,
	FareTransfer,
	Itinerary,
	RiderCategory
} from '@motis-project/motis-client';
import { language } from '$lib/i18n/translation';

export const formatAmount = (amount: number, currency: string): string =>
	new Intl.NumberFormat(language, { style: 'currency', currency })
		.format(amount)
		.replace('-', '\u2212');

export const formatTotal = (p: FareProfile): string | undefined =>
	p.totalAmount !== undefined && p.currency ? formatAmount(p.totalAmount, p.currency) : undefined;

export const defaultFare = (it: Itinerary): string | undefined => {
	const p = it.fareOptions?.[0]?.profiles[0];
	return p ? formatTotal(p) : undefined;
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

export const matchesCategory = (
	x: { riderCategory?: RiderCategory },
	category: string | undefined
): boolean =>
	category === undefined ||
	x.riderCategory === undefined ||
	x.riderCategory.riderCategoryName === category;

export const shownProducts = (
	products: FareProduct[],
	category: string | undefined,
	allowedMedia: string[] | undefined
): FareProduct[] => {
	const ofCategory = products.filter((p) => matchesCategory(p, category));
	const allowed = ofCategory.filter(
		(p) => !p.media || allowedMedia === undefined || allowedMedia.includes(mediaName(p.media))
	);
	return ofCategory.filter(
		(p) =>
			allowed.includes(p) ||
			(p.media?.fareMediaType === 'NONE' &&
				!allowed.some((q) => q.name === p.name && q.amount <= p.amount))
	);
};

export const fareCategories = (it: Itinerary): { names: string[]; initial: string | undefined } => {
	const all: RiderCategory[] = [];
	const add = (x: { riderCategory?: RiderCategory }) => {
		if (x.riderCategory) {
			all.push(x.riderCategory);
		}
	};
	const addProducts = (products: FareProduct[]) => products.forEach(add);
	for (const t of it.fareTransfers ?? []) {
		t.effectiveFareLegProducts.forEach((rules) => rules.forEach(addProducts));
		addProducts(t.transferProducts ?? []);
	}
	for (const o of it.fareOptions ?? []) {
		o.profiles.forEach(add);
	}
	const names = [...new Set(all.map((c) => c.riderCategoryName))];
	const initial = all.find((c) => c.isDefaultFareCategory)?.riderCategoryName ?? names[0];
	return { names, initial };
};

export const isApplicable = (q: FareProduct, p: FareProfile): boolean => {
	const rider =
		!q.riderCategory ||
		(p.riderCategory
			? q.riderCategory.riderCategoryName === p.riderCategory.riderCategoryName
			: q.riderCategory.isDefaultFareCategory);
	const media =
		!q.media ||
		q.media.fareMediaType === 'NONE' ||
		!p.media ||
		mediaName(q.media) === mediaName(p.media);
	return rider && media;
};

export const missingFareLegs = (o: FareOption, p: FareProfile): number[] => {
	const out: number[] = [];
	let pos = 0;
	for (const t of o.fareTransfers) {
		const products = t.effectiveFareLegProducts[0].flat();
		if (t.rule === undefined && products.length > 0 && !products.some((q) => isApplicable(q, p))) {
			out.push(pos);
		}
		pos += t.effectiveFareLegProducts.length;
	}
	return out;
};

const paidProducts = (t: FareTransfer): FareProduct[][] => [
	...t.effectiveFareLegProducts
		.filter((_, j) => t.rule === undefined || t.rule === 'A_AB_B' || (t.rule === 'A_AB' && j === 0))
		.map((rules) => rules.flat()),
	...(t.transferProducts?.length ? [t.transferProducts] : [])
];

const paidMedia = (o: FareOption, p: FareProfile): { media: FareMedia[]; extra: FareMedia[] } => {
	if (!p.media) {
		return { media: [], extra: [] };
	}
	const own = (q: FareProduct) =>
		q.media !== undefined && mediaName(q.media) === mediaName(p.media!);
	let ownUsed = false;
	const extra: FareMedia[] = [];
	for (const products of o.fareTransfers.flatMap(paidProducts)) {
		const applicable = products.filter((q) => isApplicable(q, p));
		const min = Math.min(...applicable.map((q) => q.amount));
		const cheapest = applicable.filter((q) => q.amount === min);
		if (cheapest.some(own)) {
			ownUsed = true;
		} else if (cheapest.length > 0 && cheapest.every((q) => q.media)) {
			const m = cheapest[0].media!;
			if (!extra.some((x) => mediaName(x) === mediaName(m))) {
				extra.push(m);
			}
		}
	}
	return ownUsed || extra.length === 0 ? { media: [p.media], extra } : { media: extra, extra: [] };
};

export const fareLegAgencies = (it: Itinerary): string[] => {
	const offsets: number[] = [];
	let n = 0;
	for (const t of it.fareTransfers ?? []) {
		offsets.push(n);
		n += t.effectiveFareLegProducts.length;
	}
	const out: string[] = new Array(n).fill('');
	for (const l of it.legs) {
		if (l.fareTransferIndex !== undefined && l.effectiveFareLegIndex !== undefined) {
			const p = offsets[l.fareTransferIndex] + l.effectiveFareLegIndex;
			out[p] ||= l.agencyName ?? l.routeShortName ?? '';
		}
	}
	return out;
};

export const formatList = (items: string[]): string =>
	new Intl.ListFormat(language, { style: 'long', type: 'conjunction' }).format(items);

export type FareLine = {
	option: number;
	media: FareMedia[];
	extra: FareMedia[];
	amount: number | undefined;
	currency: string | undefined;
	missing: string[];
	covered: string[];
};

export const fareLines = (
	it: Itinerary,
	category: string | undefined,
	defaultCategory: string | undefined
): FareLine[] => {
	const agencies = fareLegAgencies(it);
	const lines: FareLine[] = [];
	(it.fareOptions ?? []).forEach((o, i) => {
		const profiles = o.profiles.filter(
			(p) => (p.riderCategory?.riderCategoryName ?? defaultCategory) === category
		);
		for (const p of profiles.filter((p) => p.media || p.riderCategory || profiles.length === 1)) {
			const missingLegs = missingFareLegs(o, p);
			const missing = [...new Set(missingLegs.map((x) => agencies[x]).filter((x) => x))];
			const covered = [...new Set(agencies.filter((x, j) => x && !missingLegs.includes(j)))];
			if (p.currency === undefined) {
				continue;
			}
			const { media, extra } = paidMedia(o, p);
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
			for (const m of media.filter((m) => !line.media.some((x) => mediaName(x) === mediaName(m)))) {
				line.media.push(m);
			}
		}
	});
	const incomplete = (l: FareLine) => (l.missing.length > 0 ? 1 : 0);
	return lines.sort(
		(a, b) => incomplete(a) - incomplete(b) || (a.amount ?? Infinity) - (b.amount ?? Infinity)
	);
};
