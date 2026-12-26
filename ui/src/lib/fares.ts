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

export const defaultFare = (it: Itinerary): string | undefined => {
	const first = it.fareOptions?.[0];
	const p = first?.profiles[0];
	if (!p) {
		return undefined;
	}
	if (p.totalAmount !== undefined) {
		return formatTotal(p);
	}
	const parts = first.profiles.filter((x) => x.fareTransferIndices && !x.riderCategory && !x.media);
	return parts.length === 0 || parts.some((x) => x.totalAmount === undefined)
		? undefined
		: formatSums(parts.map((x) => ({ amount: x.totalAmount, currency: x.currency })));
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

const categoriesOf = (
	transfers: FareTransfer[],
	profiles: FareProfile[]
): { names: string[]; initial: string | undefined } => {
	const all: RiderCategory[] = [];
	const add = (x: { riderCategory?: RiderCategory }) => {
		if (x.riderCategory) {
			all.push(x.riderCategory);
		}
	};
	const addProducts = (products: FareProduct[]) => products.forEach(add);
	for (const t of transfers) {
		t.effectiveFareLegProducts.forEach((rules) => rules.forEach(addProducts));
		(t.transferProducts ?? []).forEach(addProducts);
	}
	profiles.forEach(add);
	const names = [...new Set(all.map((c) => c.riderCategoryName))];
	const initial = all.find((c) => c.isDefaultFareCategory)?.riderCategoryName ?? names[0];
	return { names, initial };
};

export const fareCategories = (it: Itinerary): { names: string[]; initial: string | undefined } =>
	categoriesOf(
		it.fareTransfers ?? [],
		(it.fareOptions ?? []).flatMap((o) => o.profiles)
	);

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

const covers = (p: FareProfile, i: number): boolean =>
	p.fareTransferIndices === undefined || p.fareTransferIndices.includes(i);

export const missingFareLegs = (o: FareOption, p: FareProfile): number[] => {
	const out: number[] = [];
	let pos = 0;
	o.fareTransfers.forEach((t, i) => {
		const products = t.effectiveFareLegProducts[0].flat();
		if (
			covers(p, i) &&
			t.rules === undefined &&
			products.length > 0 &&
			!products.some((q) => isApplicable(q, p))
		) {
			out.push(pos);
		}
		pos += t.effectiveFareLegProducts.length;
	});
	return out;
};

const fareLegPositions = (o: FareOption, p: FareProfile): number[] => {
	const out: number[] = [];
	let pos = 0;
	o.fareTransfers.forEach((t, i) => {
		for (let j = 0; j !== t.effectiveFareLegProducts.length; ++j, ++pos) {
			if (covers(p, i)) {
				out.push(pos);
			}
		}
	});
	return out;
};

export const isPaidFareLeg = (t: FareTransfer, j: number): boolean =>
	t.rules === undefined || (j === 0 ? t.rules[0] !== 'AB' : t.rules[j - 1] === 'A_AB_B');

const paidProducts = (t: FareTransfer): FareProduct[][] => [
	...t.effectiveFareLegProducts.filter((_, j) => isPaidFareLeg(t, j)).map((rules) => rules.flat()),
	...(t.transferProducts ?? []).filter((products) => products.length > 0)
];

const paidMedia = (o: FareOption, p: FareProfile): { media: FareMedia[]; extra: FareMedia[] } => {
	if (!p.media) {
		return { media: [], extra: [] };
	}
	const own = (q: FareProduct) =>
		q.media !== undefined && mediaName(q.media) === mediaName(p.media!);
	let ownUsed = false;
	const extra: FareMedia[] = [];
	for (const products of o.fareTransfers.filter((_, i) => covers(p, i)).flatMap(paidProducts)) {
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
	indices: number[] | undefined;
};

export const fareLines = (
	it: Itinerary,
	category: string | undefined,
	defaultCategory: string | undefined,
	start?: number
): FareLine[] => {
	const agencies = fareLegAgencies(it);
	const lines: FareLine[] = [];
	(it.fareOptions ?? []).forEach((o, i) => {
		const profiles = o.profiles.filter(
			(p) =>
				p.fareTransferIndices?.[0] === start &&
				(p.riderCategory?.riderCategoryName ?? defaultCategory) === category
		);
		for (const p of profiles.filter((p) => p.media || p.riderCategory || profiles.length === 1)) {
			const missingLegs = missingFareLegs(o, p);
			const missing = [...new Set(missingLegs.map((x) => agencies[x]).filter((x) => x))];
			const positions = fareLegPositions(o, p);
			const covered = [
				...new Set(
					agencies.filter((x, j) => x && positions.includes(j) && !missingLegs.includes(j))
				)
			];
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
					covered,
					indices: p.fareTransferIndices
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

export type FareBlock = {
	indices: number[];
	agencies: string[];
	categories: string[];
	initialCategory: string | undefined;
};

export const fareBlocks = (it: Itinerary): FareBlock[] => {
	const first = it.fareOptions?.[0];
	if (!first || !it.fareTransfers) {
		return [];
	}
	const agencies = fareLegAgencies(it);
	const byStart = new Map<number, number[]>();
	for (const p of first.profiles) {
		const x = p.fareTransferIndices;
		if (x?.length && !byStart.has(x[0])) {
			byStart.set(x[0], x);
		}
	}
	return [...byStart.values()]
		.sort((a, b) => a[0] - b[0])
		.map((indices) => {
			const profile = { fareTransferIndices: indices };
			const positions = fareLegPositions(first, profile);
			const { names, initial } = categoriesOf(
				indices.map((i) => it.fareTransfers![i]),
				(it.fareOptions ?? [])
					.flatMap((o) => o.profiles)
					.filter((p) => p.fareTransferIndices?.[0] === indices[0])
			);
			return {
				indices,
				agencies: [...new Set(positions.map((j) => agencies[j]).filter((x) => x))],
				categories: names,
				initialCategory: initial
			};
		});
};

export const combinedTransfers = (
	it: Itinerary,
	blocks: FareBlock[],
	picks: (FareLine | undefined)[]
): FareTransfer[] | undefined => {
	const first = it.fareOptions?.[0];
	if (!first) {
		return undefined;
	}
	const out: FareTransfer[] = [];
	for (let i = 0; i < first.fareTransfers.length; ) {
		const b = blocks.findIndex((x) => x.indices[0] === i);
		const pick = b === -1 ? undefined : picks[b];
		if (b !== -1 && pick?.indices && pick.option !== 0) {
			const o = it.fareOptions![pick.option];
			out.push(...pick.indices.map((j) => o.fareTransfers[j]));
			i += blocks[b].indices.length;
		} else {
			out.push(first.fareTransfers[i]);
			++i;
		}
	}
	return out;
};

export const fareLegBlock = (it: Itinerary, blocks: FareBlock[]): number[] => {
	const first = it.fareOptions?.[0];
	if (!first) {
		return [];
	}
	const out: number[] = [];
	blocks.forEach((b, k) => {
		for (const j of fareLegPositions(first, { fareTransferIndices: b.indices })) {
			out[j] = k;
		}
	});
	return out;
};

export type FareOptionsBlock = {
	title: string | undefined;
	lines: FareLine[];
	selected: number;
	category: string | undefined;
	categories: string[];
};
