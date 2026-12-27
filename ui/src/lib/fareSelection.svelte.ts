import type {
	FareMedia,
	FareOption,
	FareProfile,
	FeedFares,
	FeedFareTransfer,
	Itinerary,
	Leg
} from '@motis-project/motis-client';
import {
	agenciesWithoutFares,
	fareLegAgencies,
	formatList,
	formatSums,
	mediaName,
	unique,
	type Profile
} from '$lib/fares';

type FareLeg = {
	option: FareOption;
	transfer: FeedFareTransfer;
	feed: number;
	index: number;
	position: number;
};

const fareLegOf = (option: FareOption, feed: number, index: number): FareLeg | undefined => {
	const transfer = option.fareTransfers.find((t) => t.effectiveFareLegIndices.includes(index));
	const position = transfer?.effectiveFareLegIndices.indexOf(index) ?? -1;
	return transfer && { option, transfer, feed, index, position };
};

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

const riderCategoryNamesOf = (s: FeedFares): { names: string[]; initial: string | undefined } => {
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

type FareLine = {
	option: number;
	media: FareMedia[];
	extra: FareMedia[];
	amount: number;
	currency: string;
	missing: string[];
	covered: string[];
};

const fareLines = (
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

export class FareSelection {
	private readonly itinerary: Itinerary;
	private selection: number[];
	private selectedRiderCategoryNames: (string | undefined)[];

	constructor(itinerary: Itinerary) {
		this.itinerary = itinerary;
		const feeds = itinerary.feedFares ?? [];
		this.selection = $state(feeds.map(() => 0));
		this.selectedRiderCategoryNames = $state(feeds.map((s) => riderCategoryNamesOf(s).initial));
	}

	blocks = $derived.by((): FareOptionsBlock[] => {
		const it = this.itinerary;
		const feeds = it.feedFares ?? [];
		return feeds.map((s, i) => {
			const { names, initial } = riderCategoryNamesOf(s);
			const agencies = unique(fareLegAgencies(it, i).filter((x) => x));
			return {
				title: feeds.length > 1 ? formatList(agencies) : undefined,
				lines: fareLines(it, i, this.selectedRiderCategoryNames[i], initial),
				selected: this.selection[i],
				riderCategoryName: this.selectedRiderCategoryNames[i],
				riderCategoryNames: names
			};
		});
	});

	private selectedLines = $derived(this.blocks.map((b) => b.lines[b.selected]));

	total = $derived.by((): { sum: string; missing: string[] } | undefined => {
		const it = this.itinerary;
		const picks = this.selectedLines.filter((_, i) => this.blocks[i].lines.length > 0);
		const withoutFares = agenciesWithoutFares(it);
		const sum = formatSums(picks);
		if (sum === undefined || (this.blocks.length < 2 && withoutFares.length === 0)) {
			return undefined;
		}
		const missing = this.blocks.flatMap((b, i) =>
			b.lines.length === 0 ? fareLegAgencies(it, i) : b.lines[b.selected].missing
		);
		return { sum, missing: unique([...missing, ...withoutFares].filter((x) => x)) };
	});

	select = (block: number, i: number) => {
		this.selection[block] = i;
	};

	setRiderCategoryName = (block: number, name: string) => {
		this.selectedRiderCategoryNames[block] = name;
		this.selection[block] = 0;
	};

	profileOf = (feed: number): Profile => {
		const mediaNames = (this.selectedLines[feed]?.media ?? []).map(mediaName);
		return {
			riderCategoryName: this.selectedRiderCategoryNames[feed],
			mediaNames: mediaNames.length === 0 ? undefined : mediaNames
		};
	};

	fareLeg = (l: Leg): FareLeg | undefined => {
		const feed = l.feedFaresIndex;
		if (feed === undefined || l.feedFareLegIndex === undefined) {
			return undefined;
		}
		const options = this.itinerary.feedFares?.[feed]?.options ?? [];
		const option = options[this.selectedLines[feed]?.option ?? 0];
		return option && fareLegOf(option, feed, l.feedFareLegIndex);
	};
}
