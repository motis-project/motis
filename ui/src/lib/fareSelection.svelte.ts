import type {
	FareMedia,
	FareProfile,
	FeedFares,
	Itinerary,
	Leg,
	RiderCategory
} from '@motis-project/motis-client';
import {
	deduplicate,
	formatList,
	formatSums,
	getAgenciesWithoutFares,
	getFareLegAgencies,
	getMediaName,
	getProducts
} from '$lib/fares';

export type FareLeg = {
	feedFares: FeedFares;
	profile: FareProfile;
	effectiveFareLegIndex: number;
	isJoinedWithPreviousLeg: boolean;
};

const getUsedMedia = (feedFares: FeedFares, profile: FareProfile): FareMedia[] =>
	deduplicate(
		getProducts(
			feedFares,
			profile.fareLegProducts.flatMap((fareLeg) => fareLeg.picked)
		).flatMap((p) => (p.media ? [p.media] : [])),
		getMediaName
	);

const getFareRowMedia = (
	feedFares: FeedFares,
	profile: FareProfile
): { media: FareMedia[]; additionalMedia: FareMedia[] } => {
	const profileMedia = profile.media;
	if (!profileMedia) {
		return { media: [], additionalMedia: [] };
	}
	const productMedia = getUsedMedia(feedFares, profile);
	const additionalMedia = productMedia.filter(
		(m) => getMediaName(m) !== getMediaName(profileMedia)
	);
	return additionalMedia.length < productMedia.length || additionalMedia.length === 0
		? { media: [profileMedia], additionalMedia }
		: { media: additionalMedia, additionalMedia: [] };
};

type RiderCategoryChoices = { riderCategories: RiderCategory[]; initial: string | undefined };

const getRiderCategoryChoices = (feedFares: FeedFares): RiderCategoryChoices => {
	const riderCategories = deduplicate(
		feedFares.profiles.flatMap((x) => x.riderCategory ?? []),
		(c) => c.riderCategoryName
	);
	const initial =
		riderCategories.find((c) => c.isDefaultFareCategory)?.riderCategoryName ??
		riderCategories[0]?.riderCategoryName;
	return { riderCategories, initial };
};

type FareRow = {
	profile: FareProfile;
	media: FareMedia[];
	additionalMedia: FareMedia[];
	amount: number;
	currency: string;
	unpricedAgencies: string[];
	pricedAgencies: string[];
};

const getFareRows = (
	feedFares: FeedFares,
	agencies: string[],
	riderCategoryName: string | undefined,
	defaultRiderCategoryName: string | undefined
): FareRow[] => {
	const profiles = feedFares.profiles.filter(
		(p) => (p.riderCategory?.riderCategoryName ?? defaultRiderCategoryName) === riderCategoryName
	);
	const fareRows = profiles
		.filter((p) => p !== feedFares.profiles[0] || profiles.length === 1)
		.flatMap((profile): FareRow[] => {
			if (profile.currency === undefined || profile.totalAmount === undefined) {
				return [];
			}
			const unpricedLegs = profile.fareLegProducts.flatMap((fareLeg, i) =>
				fareLeg.unpriced ? [i] : []
			);
			return [
				{
					profile,
					...getFareRowMedia(feedFares, profile),
					amount: profile.totalAmount,
					currency: profile.currency,
					unpricedAgencies: deduplicate(unpricedLegs.map((x) => agencies[x]).filter((x) => x)),
					pricedAgencies: deduplicate(agencies.filter((x, j) => x && !unpricedLegs.includes(j)))
				}
			];
		});
	const isIncomplete = (r: FareRow) => r.unpricedAgencies.length > 0;
	return fareRows.sort(
		(a, b) => Number(isIncomplete(a)) - Number(isIncomplete(b)) || a.amount - b.amount
	);
};

export type FareOptionsBlock = {
	title: string | undefined;
	fareRows: FareRow[];
	selected: number;
	riderCategoryName: string | undefined;
	riderCategoryNames: string[];
	eligibilityUrl: string | undefined;
};

export class FareSelection {
	private readonly itinerary: Itinerary;
	private readonly feedFares: FeedFares[];
	private readonly agenciesPerFeed: string[][];
	private readonly riderCategoryChoices: RiderCategoryChoices[];
	private selectedFareRowIndices: number[];
	private selectedRiderCategoryNames: (string | undefined)[];

	constructor(itinerary: Itinerary) {
		this.itinerary = itinerary;
		this.feedFares = itinerary.feedFares ?? [];
		this.agenciesPerFeed = this.feedFares.map((_, i) => getFareLegAgencies(itinerary, i));
		this.riderCategoryChoices = this.feedFares.map(getRiderCategoryChoices);
		this.selectedFareRowIndices = $state(this.feedFares.map(() => 0));
		this.selectedRiderCategoryNames = $state(this.riderCategoryChoices.map((c) => c.initial));
	}

	blocks = $derived.by((): FareOptionsBlock[] =>
		this.feedFares.map((feedFares, feedFaresIndex) => ({
			title:
				this.feedFares.length > 1
					? formatList(deduplicate(this.agenciesPerFeed[feedFaresIndex].filter((x) => x)))
					: undefined,
			fareRows: getFareRows(
				feedFares,
				this.agenciesPerFeed[feedFaresIndex],
				this.selectedRiderCategoryNames[feedFaresIndex],
				this.riderCategoryChoices[feedFaresIndex].initial
			),
			selected: this.selectedFareRowIndices[feedFaresIndex],
			riderCategoryName: this.selectedRiderCategoryNames[feedFaresIndex],
			riderCategoryNames: this.riderCategoryChoices[feedFaresIndex].riderCategories.map(
				(c) => c.riderCategoryName
			),
			eligibilityUrl: this.riderCategoryChoices[feedFaresIndex].riderCategories.find(
				(c) => c.riderCategoryName === this.selectedRiderCategoryNames[feedFaresIndex]
			)?.eligibilityUrl
		}))
	);

	private selectedFareRows = $derived(
		this.blocks.map((b): FareRow | undefined => b.fareRows[b.selected])
	);

	total = $derived.by((): { sum: string; unpricedAgencies: string[] } | undefined => {
		const agenciesWithoutFareData = getAgenciesWithoutFares(this.itinerary);
		const sum = formatSums(this.selectedFareRows.filter((r) => r !== undefined));
		if (sum === undefined || (this.blocks.length < 2 && agenciesWithoutFareData.length === 0)) {
			return undefined;
		}
		const unpricedAgencies = this.selectedFareRows.flatMap(
			(fareRow, feedFaresIndex) => fareRow?.unpricedAgencies ?? this.agenciesPerFeed[feedFaresIndex]
		);
		return {
			sum,
			unpricedAgencies: deduplicate(
				[...unpricedAgencies, ...agenciesWithoutFareData].filter((x) => x)
			)
		};
	});

	select = (feedFaresIndex: number, fareRowIndex: number) => {
		this.selectedFareRowIndices[feedFaresIndex] = fareRowIndex;
	};

	setRiderCategoryName = (feedFaresIndex: number, name: string) => {
		this.selectedRiderCategoryNames[feedFaresIndex] = name;
		this.selectedFareRowIndices[feedFaresIndex] = 0;
	};

	getFareLeg = (leg: Leg): FareLeg | undefined => {
		const { feedFaresIndex, effectiveFareLegIndex } = leg;
		if (feedFaresIndex === undefined || effectiveFareLegIndex === undefined) {
			return undefined;
		}
		const feedFares = this.feedFares[feedFaresIndex];
		const profile = this.selectedFareRows[feedFaresIndex]?.profile;
		if (feedFares === undefined || profile === undefined) {
			return undefined;
		}
		// This leg and the previous transit leg are the same effective fare leg
		// (joined by a leg join rule, or interlined with the previous leg).
		const firstLegOfFareLeg = this.itinerary.legs.find(
			(l) =>
				l.feedFaresIndex === feedFaresIndex && l.effectiveFareLegIndex === effectiveFareLegIndex
		);
		return {
			feedFares,
			profile,
			effectiveFareLegIndex,
			isJoinedWithPreviousLeg: firstLegOfFareLeg !== leg
		};
	};
}
