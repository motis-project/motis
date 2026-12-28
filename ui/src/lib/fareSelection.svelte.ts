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
	deduplicate,
	formatList,
	formatSums,
	getAgenciesWithoutFares,
	getFareLegAgencies,
	getMediaName,
	getProducts,
	type ProductFilter
} from '$lib/fares';

export type FareLeg = {
	feedFares: FeedFares;
	option: FareOption;
	transfer: FeedFareTransfer;
	feedFaresIndex: number;
	feedFareLegIndex: number;
	positionInTransfer: number;
};

const findFareLeg = (
	feedFares: FeedFares,
	option: FareOption,
	feedFaresIndex: number,
	feedFareLegIndex: number
): FareLeg | undefined => {
	const transfer = option.fareTransfers.find((t) =>
		t.effectiveFareLegIndices.includes(feedFareLegIndex)
	);
	const positionInTransfer = transfer?.effectiveFareLegIndices.indexOf(feedFareLegIndex) ?? -1;
	return (
		transfer && {
			feedFares,
			option,
			transfer,
			feedFaresIndex,
			feedFareLegIndex,
			positionInTransfer
		}
	);
};

const getUsedMedia = (feedFares: FeedFares, profile: FareProfile): FareMedia[] =>
	deduplicate(
		getProducts(
			feedFares,
			profile.pickedProducts
				.flatMap((picked) => [picked.transferProduct, picked.legProduct])
				.flatMap((productIdx) => productIdx ?? [])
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

const getRiderCategoryNames = (
	feedFares: FeedFares
): { names: string[]; initial: string | undefined } => {
	const option = feedFares.options[0];
	const products = getProducts(feedFares, [
		...option.effectiveFareLegProducts.flat(),
		...option.fareTransfers.flatMap((t) => t.transferProducts.flat())
	]);
	const riderCategories = [...products, ...feedFares.options.flatMap((o) => o.profiles)].flatMap(
		(x) => x.riderCategory ?? []
	);
	const names = deduplicate(riderCategories.map((c) => c.riderCategoryName));
	const initial =
		riderCategories.find((c) => c.isDefaultFareCategory)?.riderCategoryName ?? names[0];
	return { names, initial };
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
};

export class FareSelection {
	private readonly itinerary: Itinerary;
	private readonly feedFares: FeedFares[];
	private readonly agenciesPerFeed: string[][];
	private readonly riderCategoryChoices: { names: string[]; initial: string | undefined }[];
	private selectedFareGroupIndices: number[];
	private selectedRiderCategoryNames: (string | undefined)[];

	constructor(itinerary: Itinerary) {
		this.itinerary = itinerary;
		this.feedFares = itinerary.feedFares ?? [];
		this.agenciesPerFeed = this.feedFares.map((_, i) => getFareLegAgencies(itinerary, i));
		this.riderCategoryChoices = this.feedFares.map(getRiderCategoryNames);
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
			riderCategoryNames: this.riderCategoryChoices[feedFaresIndex].names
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

	getProductFilter = (feedFaresIndex: number): ProductFilter => {
		const mediaNames = (this.selectedFareGroups[feedFaresIndex]?.media ?? []).map(getMediaName);
		return {
			riderCategoryName: this.selectedRiderCategoryNames[feedFaresIndex],
			mediaNames: mediaNames.length === 0 ? undefined : mediaNames
		};
	};

	getSelectedProfiles = (feedFaresIndex: number): FareProfile[] =>
		this.selectedFareGroups[feedFaresIndex]?.profiles ?? [];

	getFareLeg = (leg: Leg): FareLeg | undefined => {
		const feedFaresIndex = leg.feedFaresIndex;
		if (feedFaresIndex === undefined || leg.feedFareLegIndex === undefined) {
			return undefined;
		}
		const option =
			this.feedFares[feedFaresIndex]?.options[
				this.selectedFareGroups[feedFaresIndex]?.optionIndex ?? 0
			];
		return (
			option &&
			findFareLeg(this.feedFares[feedFaresIndex], option, feedFaresIndex, leg.feedFareLegIndex)
		);
	};
}
