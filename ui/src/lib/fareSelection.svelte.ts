import type { Itinerary, Leg } from '@motis-project/motis-client';
import {
	fareCategories,
	fareLegAgencies,
	fareLegOf,
	fareLines,
	formatList,
	formatSums,
	mediaName,
	unique,
	type FareLeg,
	type FareOptionsBlock
} from '$lib/fares';

export class FareSelection {
	#itinerary: () => Itinerary;
	#selection = $state<number[]>([]);
	#categories = $state<(string | undefined)[]>([]);

	constructor(itinerary: () => Itinerary) {
		this.#itinerary = itinerary;
		$effect(() => {
			const systems = this.#itinerary().fareSystems ?? [];
			this.#selection = systems.map(() => 0);
			this.#categories = systems.map((s) => fareCategories(s).initial);
		});
	}

	blocks = $derived.by((): FareOptionsBlock[] => {
		const it = this.#itinerary();
		const systems = it.fareSystems ?? [];
		return systems.map((s, i) => {
			const { names, initial } = fareCategories(s);
			const agencies = unique(fareLegAgencies(it, i).filter((x) => x));
			return {
				title: systems.length > 1 ? formatList(agencies) : undefined,
				lines: fareLines(it, i, this.#categories[i], initial),
				selected: this.#selection[i] ?? 0,
				category: this.#categories[i],
				categories: names
			};
		});
	});

	#selectedLines = $derived(this.blocks.map((b) => b.lines[b.selected]));

	total = $derived.by(() => {
		const picks = this.#selectedLines.filter((_, i) => this.blocks[i].lines.length > 0);
		if (this.blocks.length < 2 || picks.length === 0) {
			return undefined;
		}
		if (picks.some((l) => l?.amount === undefined)) {
			return undefined;
		}
		return formatSums(picks.map((l) => ({ amount: l!.amount, currency: l!.currency })));
	});

	select = (block: number, i: number) => {
		this.#selection[block] = i;
	};

	setCategory = (block: number, c: string) => {
		this.#categories[block] = c;
		this.#selection[block] = 0;
	};

	legCategory = (l: Leg) => this.#categories[l.fareSystemIndex ?? -1];

	legMedia = (l: Leg) => {
		const names = (this.#selectedLines[l.fareSystemIndex ?? -1]?.media ?? []).map(mediaName);
		return names.length === 0 ? undefined : names;
	};

	fareLeg = (l: Leg): FareLeg | undefined => {
		if (l.fareSystemIndex === undefined || l.effectiveFareLegIndex === undefined) {
			return undefined;
		}
		const options = this.#itinerary().fareSystems?.[l.fareSystemIndex]?.options ?? [];
		const option = options[this.#selectedLines[l.fareSystemIndex]?.option ?? 0];
		return option && fareLegOf(option, l.effectiveFareLegIndex);
	};
}
