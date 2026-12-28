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

export type FareLeg = {
	option: FareOption;
	transfer: FeedFareTransfer;
	feedFaresIndex: number;
	feedFareLegIndex: number;
	positionInTransfer: number;
};

const fareLegOf = (
	option: FareOption,
	feedFaresIndex: number,
	feedFareLegIndex: number
): FareLeg | undefined => {
	const transfer = option.fareTransfers.find((t) =>
		t.effectiveFareLegIndices.includes(feedFareLegIndex)
	);
	const positionInTransfer = transfer?.effectiveFareLegIndices.indexOf(feedFareLegIndex) ?? -1;
	return transfer && { option, transfer, feedFaresIndex, feedFareLegIndex, positionInTransfer };
};

const lineMedia = (profile: FareProfile): { media: FareMedia[]; additionalMedia: FareMedia[] } => {
	const profileMedia = profile.media;
	if (!profileMedia) {
		return { media: [], additionalMedia: [] };
	}
	const productMedia = profile.usedMedia;
	const additionalMedia = productMedia.filter((m) => mediaName(m) !== mediaName(profileMedia));
	return additionalMedia.length < productMedia.length || additionalMedia.length === 0
		? { media: [profileMedia], additionalMedia }
		: { media: additionalMedia, additionalMedia: [] };
};

const riderCategoryNamesOf = (
	feedFares: FeedFares
): { names: string[]; initial: string | undefined } => {
	const option = feedFares.options[0];
	const products = [
		...option.effectiveFareLegProducts.flat(2),
		...option.fareTransfers.flatMap((t) => t.transferProducts.flat())
	];
	const riderCategories = [...products, ...feedFares.options.flatMap((o) => o.profiles)].flatMap(
		(x) => x.riderCategory ?? []
	);
	const names = unique(riderCategories.map((c) => c.riderCategoryName));
	const initial =
		riderCategories.find((c) => c.isDefaultFareCategory)?.riderCategoryName ?? names[0];
	return { names, initial };
};

type FareLine = {
	optionIndex: number;
	media: FareMedia[];
	additionalMedia: FareMedia[];
	amount: number;
	currency: string;
	unpricedAgencies: string[];
	pricedAgencies: string[];
};

const fareLines = (
	feedFares: FeedFares,
	agencies: string[],
	riderCategoryName: string | undefined,
	defaultRiderCategoryName: string | undefined
): FareLine[] => {
	const lines: FareLine[] = [];
	feedFares.options.forEach((option, optionIndex) => {
		const profiles = option.profiles.filter(
			(p) => (p.riderCategory?.riderCategoryName ?? defaultRiderCategoryName) === riderCategoryName
		);
		for (const profile of profiles.filter(
			(p) => p.media || p.riderCategory || profiles.length === 1
		)) {
			if (profile.currency === undefined || profile.totalAmount === undefined) {
				continue;
			}
			const unpricedLegs = profile.unpricedFareLegs;
			const unpricedAgencies = unique(unpricedLegs.map((x) => agencies[x]).filter((x) => x));
			const pricedAgencies = unique(agencies.filter((x, j) => x && !unpricedLegs.includes(j)));
			const { media, additionalMedia } = lineMedia(profile);
			const mediaKey = (media: FareMedia[]) => media.map(mediaName).join();
			let line = lines.find(
				(l) =>
					l.optionIndex === optionIndex &&
					l.amount === profile.totalAmount &&
					l.currency === profile.currency &&
					l.unpricedAgencies.join() === unpricedAgencies.join() &&
					mediaKey(l.additionalMedia) === mediaKey(additionalMedia)
			);
			if (!line) {
				line = {
					optionIndex,
					media: [],
					additionalMedia,
					amount: profile.totalAmount,
					currency: profile.currency,
					unpricedAgencies,
					pricedAgencies
				};
				lines.push(line);
			}
			line.media = unique([...line.media, ...media], mediaName);
		}
	});
	const incomplete = (l: FareLine) => (l.unpricedAgencies.length > 0 ? 1 : 0);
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
	private readonly feedFares: FeedFares[];
	private readonly agenciesPerFeed: string[][];
	private readonly riderCategoryChoices: { names: string[]; initial: string | undefined }[];
	private selectedLineIndices: number[];
	private selectedRiderCategoryNames: (string | undefined)[];

	constructor(itinerary: Itinerary) {
		this.itinerary = itinerary;
		this.feedFares = itinerary.feedFares ?? [];
		this.agenciesPerFeed = this.feedFares.map((_, i) => fareLegAgencies(itinerary, i));
		this.riderCategoryChoices = this.feedFares.map(riderCategoryNamesOf);
		this.selectedLineIndices = $state(this.feedFares.map(() => 0));
		this.selectedRiderCategoryNames = $state(this.riderCategoryChoices.map((c) => c.initial));
	}

	blocks = $derived.by((): FareOptionsBlock[] =>
		this.feedFares.map((feedFares, feedFaresIndex) => ({
			title:
				this.feedFares.length > 1
					? formatList(unique(this.agenciesPerFeed[feedFaresIndex].filter((x) => x)))
					: undefined,
			lines: fareLines(
				feedFares,
				this.agenciesPerFeed[feedFaresIndex],
				this.selectedRiderCategoryNames[feedFaresIndex],
				this.riderCategoryChoices[feedFaresIndex].initial
			),
			selected: this.selectedLineIndices[feedFaresIndex],
			riderCategoryName: this.selectedRiderCategoryNames[feedFaresIndex],
			riderCategoryNames: this.riderCategoryChoices[feedFaresIndex].names
		}))
	);

	private selectedLines = $derived(
		this.blocks.map((b): FareLine | undefined => b.lines[b.selected])
	);

	total = $derived.by((): { sum: string; unpricedAgencies: string[] } | undefined => {
		const agenciesWithoutFareData = agenciesWithoutFares(this.itinerary);
		const sum = formatSums(this.selectedLines.filter((l) => l !== undefined));
		if (sum === undefined || (this.blocks.length < 2 && agenciesWithoutFareData.length === 0)) {
			return undefined;
		}
		const unpricedAgencies = this.selectedLines.flatMap(
			(line, feedFaresIndex) => line?.unpricedAgencies ?? this.agenciesPerFeed[feedFaresIndex]
		);
		return {
			sum,
			unpricedAgencies: unique([...unpricedAgencies, ...agenciesWithoutFareData].filter((x) => x))
		};
	});

	select = (feedFaresIndex: number, lineIndex: number) => {
		this.selectedLineIndices[feedFaresIndex] = lineIndex;
	};

	setRiderCategoryName = (feedFaresIndex: number, name: string) => {
		this.selectedRiderCategoryNames[feedFaresIndex] = name;
		this.selectedLineIndices[feedFaresIndex] = 0;
	};

	profileOf = (feedFaresIndex: number): Profile => {
		const mediaNames = (this.selectedLines[feedFaresIndex]?.media ?? []).map(mediaName);
		return {
			riderCategoryName: this.selectedRiderCategoryNames[feedFaresIndex],
			mediaNames: mediaNames.length === 0 ? undefined : mediaNames
		};
	};

	fareLeg = (leg: Leg): FareLeg | undefined => {
		const feedFaresIndex = leg.feedFaresIndex;
		if (feedFaresIndex === undefined || leg.feedFareLegIndex === undefined) {
			return undefined;
		}
		const option =
			this.feedFares[feedFaresIndex]?.options[this.selectedLines[feedFaresIndex]?.optionIndex ?? 0];
		return option && fareLegOf(option, feedFaresIndex, leg.feedFareLegIndex);
	};
}
