import type { Itinerary, Leg } from '@motis-project/motis-client';
import {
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
	private itinerary: () => Itinerary;
	private selection = $state<number[]>([]);
	private selectedRiderCategoryNames = $state<(string | undefined)[]>([]);

	constructor(itinerary: () => Itinerary) {
		this.itinerary = itinerary;
		$effect(() => {
			const feeds = this.itinerary().feedFares ?? [];
			this.selection = feeds.map(() => 0);
			this.selectedRiderCategoryNames = feeds.map((s) => riderCategoryNamesOf(s).initial);
		});
	}

	blocks = $derived.by((): FareOptionsBlock[] => {
		const it = this.itinerary();
		const feeds = it.feedFares ?? [];
		return feeds.map((s, i) => {
			const { names, initial } = riderCategoryNamesOf(s);
			const agencies = unique(fareLegAgencies(it, i).filter((x) => x));
			return {
				title: feeds.length > 1 ? formatList(agencies) : undefined,
				lines: fareLines(it, i, this.selectedRiderCategoryNames[i], initial),
				selected: this.selection[i] ?? 0,
				riderCategoryName: this.selectedRiderCategoryNames[i],
				riderCategoryNames: names
			};
		});
	});

	private selectedLines = $derived(this.blocks.map((b) => b.lines[b.selected]));

	total = $derived.by(() => {
		const picks = this.selectedLines.filter((_, i) => this.blocks[i].lines.length > 0);
		if (this.blocks.length < 2 || picks.length === 0) {
			return undefined;
		}
		if (picks.some((l) => l?.amount === undefined)) {
			return undefined;
		}
		return formatSums(picks.map((l) => ({ amount: l!.amount, currency: l!.currency })));
	});

	select = (block: number, i: number) => {
		this.selection[block] = i;
	};

	setRiderCategoryName = (block: number, name: string) => {
		this.selectedRiderCategoryNames[block] = name;
		this.selection[block] = 0;
	};

	legProfile = (l: Leg): Profile => {
		const feed = l.feedFaresIndex ?? -1;
		const mediaNames = (this.selectedLines[feed]?.media ?? []).map(mediaName);
		return {
			riderCategoryName: this.selectedRiderCategoryNames[feed],
			mediaNames: mediaNames.length === 0 ? undefined : mediaNames
		};
	};

	fareLeg = (l: Leg): FareLeg | undefined => {
		if (l.feedFaresIndex === undefined || l.feedFareLegIndex === undefined) {
			return undefined;
		}
		const options = this.itinerary().feedFares?.[l.feedFaresIndex]?.options ?? [];
		const option = options[this.selectedLines[l.feedFaresIndex]?.option ?? 0];
		return option && fareLegOf(option, l.feedFareLegIndex);
	};
}
