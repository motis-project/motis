import type { FareProfile, FeedFares, Itinerary, RiderCategory } from '@motis-project/motis-client';
import { deduplicate, hasUnpricedFareLegs } from '$lib/fares';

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
					amount: profile.totalAmount,
					currency: profile.currency,
					isPartial: hasUnpricedFareLegs(profile)
				}
			];
		});
	return fareRows.sort((a, b) => Number(a.isPartial) - Number(b.isPartial) || a.amount - b.amount);
};

export class FareSelection {
	readonly itinerary: Itinerary;
	readonly feedFares: FeedFares[];
	readonly riderCategoryChoices: RiderCategoryChoices[];
	selectedFareRowIndices: number[];
	selectedRiderCategoryNames: (string | undefined)[];

	constructor(itinerary: Itinerary) {
		this.itinerary = itinerary;
		this.feedFares = itinerary.feedFares ?? [];
		this.riderCategoryChoices = this.feedFares.map(getRiderCategoryChoices);
		this.selectedFareRowIndices = $state(this.feedFares.map(() => 0));
		this.selectedRiderCategoryNames = $state(this.riderCategoryChoices.map((c) => c.initial));
	}

	fareRows = $derived.by(() =>
		this.feedFares.map((feedFares, feedFaresIndex) =>
			getFareRows(
				feedFares,
				this.selectedRiderCategoryNames[feedFaresIndex],
				this.riderCategoryChoices[feedFaresIndex].initial
			)
		)
	);

	selectedFareRows = $derived(
		this.fareRows.map(
			(feedFareRows, feedFaresIndex): FareRow | undefined =>
				feedFareRows[this.selectedFareRowIndices[feedFaresIndex]]
		)
	);
}
