<script lang="ts">
	import type {
		FareOption,
		FareProduct,
		FareProfile,
		FeedFares,
		Leg
	} from '@motis-project/motis-client';
	import { getProducts } from '$lib/fares';
	import LegFares from '$lib/LegFares.svelte';
	import type { FareLeg, FareSelection } from '$lib/fareSelection.svelte';

	const {
		fareSelection,
		prevTransitLeg,
		leg
	}: {
		fareSelection: FareSelection;
		prevTransitLeg: Leg | undefined;
		leg: Leg;
	} = $props();

	const getLegProducts = (
		feedFares: FeedFares,
		option: FareOption,
		feedFareLegIndex: number
	): FareProduct[] => getProducts(feedFares, option.effectiveFareLegProducts[feedFareLegIndex]);

	const getPickedLegProducts = (
		feedFares: FeedFares,
		profiles: FareProfile[],
		feedFareLegIndex: number
	) =>
		getProducts(
			feedFares,
			profiles.flatMap((p) => p.pickedProducts[feedFareLegIndex].legProduct ?? [])
		);

	const getPickedTransferProducts = (
		feedFares: FeedFares,
		profiles: FareProfile[],
		feedFareLegIndex: number
	) =>
		getProducts(
			feedFares,
			profiles.flatMap((p) => p.pickedProducts[feedFareLegIndex].transferProduct ?? [])
		);

	const getTickets = (fareLeg: FareLeg, profiles: FareProfile[]) => {
		const { feedFares, option, transfer, feedFareLegIndex, positionInTransfer } = fareLeg;
		const firstLegCovered = option.coveredFareLegs.includes(transfer.effectiveFareLegIndices[0]);
		const firstProducts = firstLegCovered
			? getPickedTransferProducts(feedFares, profiles, transfer.effectiveFareLegIndices[1])
			: getPickedLegProducts(feedFares, profiles, transfer.effectiveFareLegIndices[0]);
		const covered = option.coveredFareLegs.includes(feedFareLegIndex);
		const alternativeProducts = covered ? [] : getLegProducts(feedFares, option, feedFareLegIndex);
		if (positionInTransfer === 0) {
			return {
				products: firstProducts,
				alternativeProducts,
				transferProducts: [],
				coveredByPreviousTicket: undefined
			};
		}
		const transferProducts =
			positionInTransfer === 1 && firstLegCovered
				? []
				: getPickedTransferProducts(feedFares, profiles, feedFareLegIndex);
		return {
			products: getPickedLegProducts(feedFares, profiles, feedFareLegIndex),
			alternativeProducts,
			transferProducts,
			coveredByPreviousTicket: transferProducts.length === 0 && covered ? firstProducts : undefined
		};
	};

	const info = $derived.by(() => {
		const fareLeg = fareSelection.getFareLeg(leg);
		if (!fareLeg) {
			return undefined;
		}
		const productFilter = fareSelection.getProductFilter(fareLeg.feedFaresIndex);
		const tickets = getTickets(fareLeg, fareSelection.getSelectedProfiles(fareLeg.feedFaresIndex));

		// This leg and the previous transit leg are the same effective fare leg
		// (joined by a leg join rule, or interlined with the previous leg).
		if (
			prevTransitLeg?.feedFaresIndex === leg.feedFaresIndex &&
			prevTransitLeg?.feedFareLegIndex === leg.feedFareLegIndex
		) {
			return {
				products: [],
				alternativeProducts: [],
				transferProducts: [],
				coveredByPreviousTicket: tickets.coveredByPreviousTicket ?? [
					...tickets.products,
					...tickets.transferProducts
				],
				productFilter
			};
		}
		return { ...tickets, productFilter };
	});
</script>

{#if info}
	<LegFares {...info} />
{/if}
