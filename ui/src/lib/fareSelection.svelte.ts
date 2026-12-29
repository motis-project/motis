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
	formatSums,
	getFeedFaresAgencies,
	getMediaName,
	getProducts,
	hasLegsWithoutFares,
	hasUnpricedFareLegs
} from '$lib/fares';

const getAdditionalMedia = (feedFares: FeedFares, profile: FareProfile): FareMedia[] => {
	const profileMedia = profile.media;
	if (!profileMedia) {
		return [];
	}
	return deduplicate(
		getProducts(
			feedFares,
			profile.fareLegProducts.flatMap((fareLeg) => fareLeg.picked)
		)
			.flatMap((p) => (p.media ? [p.media] : []))
			.filter((m) => getMediaName(m) !== getMediaName(profileMedia)),
		getMediaName
	);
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
	additionalMedia: FareMedia[];
	amount: number;
	currency: string;
	isPartial: boolean;
};

const getFareRows = (
	feedFares: FeedFares,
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
			return [
				{
					profile,
					additionalMedia: getAdditionalMedia(feedFares, profile),
					amount: profile.totalAmount,
					currency: profile.currency,
					isPartial: hasUnpricedFareLegs(profile)
				}
			];
		});
	return fareRows.sort((a, b) => Number(a.isPartial) - Number(b.isPartial) || a.amount - b.amount);
};

export type FareOptionsBlock = {
	agencies: string[];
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
		this.agenciesPerFeed = this.feedFares.map((_, i) => getFeedFaresAgencies(itinerary, i));
		this.riderCategoryChoices = this.feedFares.map(getRiderCategoryChoices);
		this.selectedFareRowIndices = $state(this.feedFares.map(() => 0));
		this.selectedRiderCategoryNames = $state(this.riderCategoryChoices.map((c) => c.initial));
	}

	blocks = $derived.by((): FareOptionsBlock[] =>
		this.feedFares.map((feedFares, feedFaresIndex) => ({
			agencies: this.agenciesPerFeed[feedFaresIndex],
			fareRows: getFareRows(
				feedFares,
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

	total = $derived.by((): { sum: string; isPartial: boolean } | undefined => {
		const hasLegsWithoutFareData = hasLegsWithoutFares(this.itinerary);
		const sum = formatSums(this.selectedFareRows.filter((r) => r !== undefined));
		if (sum === undefined || (this.blocks.length < 2 && !hasLegsWithoutFareData)) {
			return undefined;
		}
		return {
			sum,
			isPartial: hasLegsWithoutFareData || this.selectedFareRows.some((r) => r?.isPartial ?? true)
		};
	});

	select = (feedFaresIndex: number, fareRowIndex: number) => {
		this.selectedFareRowIndices[feedFaresIndex] = fareRowIndex;
	};

	setRiderCategoryName = (feedFaresIndex: number, name: string) => {
		this.selectedRiderCategoryNames[feedFaresIndex] = name;
		this.selectedFareRowIndices[feedFaresIndex] = 0;
	};

	getLegTickets = (leg: Leg) => {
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
		const { picked, alternatives, unpriced } = profile.fareLegProducts[effectiveFareLegIndex];
		const isJoinedWithPreviousLeg = firstLegOfFareLeg !== leg;
		return {
			products: isJoinedWithPreviousLeg ? [] : getProducts(feedFares, picked),
			alternativeProducts: isJoinedWithPreviousLeg ? [] : getProducts(feedFares, alternatives),
			isIncludedInTicket: !unpriced && (isJoinedWithPreviousLeg || picked.length === 0)
		};
	};
}
