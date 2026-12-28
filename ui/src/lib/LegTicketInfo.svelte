<script lang="ts">
	import type { FareOption, FareProduct, Leg } from '@motis-project/motis-client';
	import LegFares from '$lib/LegFares.svelte';
	import { applies, type Profile } from '$lib/fares';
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

	const legProducts = (option: FareOption, feedFareLegIndex: number): FareProduct[] =>
		option.effectiveFareLegProducts[feedFareLegIndex].flat();

	const coveredByTransfer = (option: FareOption, feedFareLegIndex: number, profile: Profile) =>
		option.coveredFareLegs.includes(feedFareLegIndex) &&
		!legProducts(option, feedFareLegIndex).some((p) => p.amount === 0 && applies(p, profile));

	const ticketsOf = (fareLeg: FareLeg, profile: Profile) => {
		const { option, transfer, feedFareLegIndex, positionInTransfer } = fareLeg;
		const firstLegCovered = coveredByTransfer(option, transfer.effectiveFareLegIndices[0], profile);
		const firstProducts = firstLegCovered
			? transfer.transferProducts[0]
			: legProducts(option, transfer.effectiveFareLegIndices[0]);
		if (positionInTransfer === 0) {
			return {
				products: firstProducts,
				transferProducts: [],
				coveredByPreviousTicket: undefined
			};
		}
		const covered = coveredByTransfer(option, feedFareLegIndex, profile);
		const transferProducts =
			positionInTransfer === 1 && firstLegCovered
				? []
				: transfer.transferProducts[positionInTransfer - 1];
		return {
			products: covered ? [] : legProducts(option, feedFareLegIndex),
			transferProducts,
			coveredByPreviousTicket: transferProducts.length === 0 && covered ? firstProducts : undefined
		};
	};

	const info = $derived.by(() => {
		const fareLeg = fareSelection.fareLeg(leg);
		if (!fareLeg) {
			return undefined;
		}
		const profile = fareSelection.profileOf(fareLeg.feedFaresIndex);
		const tickets = ticketsOf(fareLeg, profile);

		// This leg and the previous transit leg are the same effective fare leg
		// (joined by a leg join rule, or interlined with the previous leg).
		if (
			prevTransitLeg?.feedFaresIndex === leg.feedFaresIndex &&
			prevTransitLeg?.feedFareLegIndex === leg.feedFareLegIndex
		) {
			return {
				products: [],
				transferProducts: [],
				coveredByPreviousTicket: tickets.coveredByPreviousTicket ?? [
					...tickets.products,
					...tickets.transferProducts
				],
				profile
			};
		}
		return { ...tickets, profile };
	});
</script>

{#if info}
	<LegFares {...info} />
{/if}
