import { Banknote, CreditCard, Nfc, Smartphone, Ticket } from '@lucide/svelte';
import type {
	FareMedia,
	FareOption,
	FareProduct,
	FareProfile,
	FareSystem,
	FareTransfer,
	Itinerary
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

export const defaultFare = (it: Itinerary): string | undefined => {
	const defaults = (it.fareSystems ?? []).map((s) => s.options[0]?.profiles[0]);
	return defaults.length === 0 || defaults.some((p) => p?.totalAmount === undefined)
		? undefined
		: formatSums(defaults.map((p) => ({ amount: p!.totalAmount, currency: p!.currency })));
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

export const applies = (
	q: FareProduct,
	category: string | undefined,
	media: string[] | undefined
): boolean =>
	(category === undefined || !q.riderCategory || q.riderCategory.riderCategoryName === category) &&
	(media === undefined ||
		!q.media ||
		q.media.fareMediaType === 'NONE' ||
		media.includes(mediaName(q.media)));

export const shownProducts = (
	products: FareProduct[],
	category: string | undefined,
	media: string[] | undefined
): FareProduct[] => {
	const ok = products.filter((q) => applies(q, category, media));
	const allowed = ok.filter(
		(q) =>
			!q.media ||
			q.media.fareMediaType !== 'NONE' ||
			media === undefined ||
			media.includes(mediaName(q.media))
	);
	return ok.filter(
		(q) => allowed.includes(q) || !allowed.some((a) => a.name === q.name && a.amount <= q.amount)
	);
};

export type FareLeg = {
	option: FareOption;
	transfer: FareTransfer;
	index: number;
	position: number;
};

export const fareLegOf = (option: FareOption, index: number): FareLeg | undefined => {
	const transfer = option.fareTransfers.find((t) => t.effectiveFareLegIndices.includes(index));
	const position = transfer?.effectiveFareLegIndices.indexOf(index) ?? -1;
	return transfer && { option, transfer, index, position };
};

export const legProducts = (option: FareOption, index: number): FareProduct[] =>
	option.effectiveFareLegProducts[index].flat();

export const coveredByTransfer = ({ transfer, position }: FareLeg): boolean =>
	transfer.rules !== undefined &&
	(position === 0 ? transfer.rules[0] === 'AB' : transfer.rules[position - 1] !== 'A_AB_B');

const usedMedia = (p: FareProfile): { media: FareMedia[]; extra: FareMedia[] } => {
	if (!p.media) {
		return { media: [], extra: [] };
	}
	const used = p.usedMedia ?? [];
	const extra = used.filter((m) => mediaName(m) !== mediaName(p.media!));
	return extra.length < used.length || extra.length === 0
		? { media: [p.media], extra }
		: { media: extra, extra: [] };
};

export const fareCategories = (s: FareSystem): { names: string[]; initial: string | undefined } => {
	const option = s.options[0];
	const products = [
		...(option?.effectiveFareLegProducts.flat(2) ?? []),
		...(option?.fareTransfers ?? []).flatMap((t) => (t.transferProducts ?? []).flat())
	];
	const all = [...products, ...s.options.flatMap((o) => o.profiles)].flatMap(
		(x) => x.riderCategory ?? []
	);
	const names = unique(all.map((c) => c.riderCategoryName));
	const initial = all.find((c) => c.isDefaultFareCategory)?.riderCategoryName ?? names[0];
	return { names, initial };
};

export const fareLegAgencies = (it: Itinerary, system: number): string[] => {
	const out: string[] = [];
	for (const l of it.legs) {
		if (l.fareSystemIndex === system && l.effectiveFareLegIndex !== undefined) {
			out[l.effectiveFareLegIndex] ||= l.agencyName ?? l.routeShortName ?? '';
		}
	}
	return out;
};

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
	system: number,
	category: string | undefined,
	defaultCategory: string | undefined
): FareLine[] => {
	const agencies = fareLegAgencies(it, system);
	const lines: FareLine[] = [];
	(it.fareSystems?.[system]?.options ?? []).forEach((o, i) => {
		const profiles = o.profiles.filter(
			(p) => (p.riderCategory?.riderCategoryName ?? defaultCategory) === category
		);
		for (const p of profiles.filter((p) => p.media || p.riderCategory || profiles.length === 1)) {
			const missingLegs = p.unpricedFareLegs ?? [];
			const missing = unique(missingLegs.map((x) => agencies[x]).filter((x) => x));
			const covered = unique(agencies.filter((x, j) => x && !missingLegs.includes(j)));
			if (p.currency === undefined) {
				continue;
			}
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
	return lines.sort(
		(a, b) => incomplete(a) - incomplete(b) || (a.amount ?? Infinity) - (b.amount ?? Infinity)
	);
};

export type FareOptionsBlock = {
	title: string | undefined;
	lines: FareLine[];
	selected: number;
	category: string | undefined;
	categories: string[];
};
