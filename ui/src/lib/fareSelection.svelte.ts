import type { Itinerary, Leg } from '@motis-project/motis-client';
import {
	agenciesWithoutFares,
	fareLegAgencies,
	fareLegOf,
	fareLines,
	formatList,
	formatSums,
	mediaName,
	riderCategoryNamesOf,
	unique,
	type FareLeg,
	type FareOptionsBlock,
	type Profile
} from '$lib/fares';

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
