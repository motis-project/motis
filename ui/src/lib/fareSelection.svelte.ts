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
	profiles: FareProfile[];
	effectiveFareLegIndex: number;
	isJoinedWithPreviousLeg: boolean;
};

const getUsedMedia = (feedFares: FeedFares, profile: FareProfile): FareMedia[] =>
	deduplicate(
		getProducts(
			feedFares,
			profile.pickedProducts.flatMap((picked) => picked.products)
		).flatMap((p) => (p.media ? [p.media] : [])),
		getMediaName
	);

const getFareGroupMedia = (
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
		[...feedFares.products, ...feedFares.options.flatMap((o) => o.profiles)].flatMap(
			(x) => x.riderCategory ?? []
		),
		(c) => c.riderCategoryName
	);
	const initial =
		riderCategories.find((c) => c.isDefaultFareCategory)?.riderCategoryName ??
		riderCategories[0]?.riderCategoryName;
	return { riderCategories, initial };
};

type FareGroup = {
	optionIndex: number;
	profiles: FareProfile[];
	media: FareMedia[];
	additionalMedia: FareMedia[];
	amount: number;
	currency: string;
	unpricedAgencies: string[];
	pricedAgencies: string[];
};

const getFareGroups = (
	feedFares: FeedFares,
	agencies: string[],
	riderCategoryName: string | undefined,
	defaultRiderCategoryName: string | undefined
): FareGroup[] => {
	const fareGroups: FareGroup[] = [];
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
			const unpricedLegs = profile.pickedProducts.flatMap((picked, i) =>
				picked.unpriced ? [i] : []
			);
			const unpricedAgencies = deduplicate(unpricedLegs.map((x) => agencies[x]).filter((x) => x));
			const pricedAgencies = deduplicate(agencies.filter((x, j) => x && !unpricedLegs.includes(j)));
			const { media, additionalMedia } = getFareGroupMedia(feedFares, profile);
			const getMediaKey = (media: FareMedia[]) => media.map(getMediaName).join();
			let fareGroup = fareGroups.find(
				(l) =>
					l.optionIndex === optionIndex &&
					l.amount === profile.totalAmount &&
					l.currency === profile.currency &&
					l.unpricedAgencies.join() === unpricedAgencies.join() &&
					getMediaKey(l.additionalMedia) === getMediaKey(additionalMedia)
			);
			if (!fareGroup) {
				fareGroup = {
					optionIndex,
					profiles: [],
					media: [],
					additionalMedia,
					amount: profile.totalAmount,
					currency: profile.currency,
					unpricedAgencies,
					pricedAgencies
				};
				fareGroups.push(fareGroup);
			}
			fareGroup.profiles.push(profile);
			fareGroup.media = deduplicate([...fareGroup.media, ...media], getMediaName);
		}
	});
	const isIncomplete = (l: FareGroup) => l.unpricedAgencies.length > 0;
	return fareGroups.sort(
		(a, b) => Number(isIncomplete(a)) - Number(isIncomplete(b)) || a.amount - b.amount
	);
};

export type FareOptionsBlock = {
	title: string | undefined;
	fareGroups: FareGroup[];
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
	private selectedFareGroupIndices: number[];
	private selectedRiderCategoryNames: (string | undefined)[];

	constructor(itinerary: Itinerary) {
		this.itinerary = itinerary;
		this.feedFares = itinerary.feedFares ?? [];
		this.agenciesPerFeed = this.feedFares.map((_, i) => getFareLegAgencies(itinerary, i));
		this.riderCategoryChoices = this.feedFares.map(getRiderCategoryChoices);
		this.selectedFareGroupIndices = $state(this.feedFares.map(() => 0));
		this.selectedRiderCategoryNames = $state(this.riderCategoryChoices.map((c) => c.initial));
	}

	blocks = $derived.by((): FareOptionsBlock[] =>
		this.feedFares.map((feedFares, feedFaresIndex) => ({
			title:
				this.feedFares.length > 1
					? formatList(deduplicate(this.agenciesPerFeed[feedFaresIndex].filter((x) => x)))
					: undefined,
			fareGroups: getFareGroups(
				feedFares,
				this.agenciesPerFeed[feedFaresIndex],
				this.selectedRiderCategoryNames[feedFaresIndex],
				this.riderCategoryChoices[feedFaresIndex].initial
			),
			selected: this.selectedFareGroupIndices[feedFaresIndex],
			riderCategoryName: this.selectedRiderCategoryNames[feedFaresIndex],
			riderCategoryNames: this.riderCategoryChoices[feedFaresIndex].riderCategories.map(
				(c) => c.riderCategoryName
			),
			eligibilityUrl: this.riderCategoryChoices[feedFaresIndex].riderCategories.find(
				(c) => c.riderCategoryName === this.selectedRiderCategoryNames[feedFaresIndex]
			)?.eligibilityUrl
		}))
	);

	private selectedFareGroups = $derived(
		this.blocks.map((b): FareGroup | undefined => b.fareGroups[b.selected])
	);

	total = $derived.by((): { sum: string; unpricedAgencies: string[] } | undefined => {
		const agenciesWithoutFareData = getAgenciesWithoutFares(this.itinerary);
		const sum = formatSums(this.selectedFareGroups.filter((l) => l !== undefined));
		if (sum === undefined || (this.blocks.length < 2 && agenciesWithoutFareData.length === 0)) {
			return undefined;
		}
		const unpricedAgencies = this.selectedFareGroups.flatMap(
			(fareGroup, feedFaresIndex) =>
				fareGroup?.unpricedAgencies ?? this.agenciesPerFeed[feedFaresIndex]
		);
		return {
			sum,
			unpricedAgencies: deduplicate(
				[...unpricedAgencies, ...agenciesWithoutFareData].filter((x) => x)
			)
		};
	});

	select = (feedFaresIndex: number, fareGroupIndex: number) => {
		this.selectedFareGroupIndices[feedFaresIndex] = fareGroupIndex;
	};

	setRiderCategoryName = (feedFaresIndex: number, name: string) => {
		this.selectedRiderCategoryNames[feedFaresIndex] = name;
		this.selectedFareGroupIndices[feedFaresIndex] = 0;
	};

	getFareLeg = (leg: Leg): FareLeg | undefined => {
		const { feedFaresIndex, effectiveFareLegIndex } = leg;
		if (feedFaresIndex === undefined || effectiveFareLegIndex === undefined) {
			return undefined;
		}
		const feedFares = this.feedFares[feedFaresIndex];
		if (feedFares === undefined) {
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
			profiles: this.selectedFareGroups[feedFaresIndex]?.profiles ?? [],
			effectiveFareLegIndex,
			isJoinedWithPreviousLeg: firstLegOfFareLeg !== leg
		};
	};
}
