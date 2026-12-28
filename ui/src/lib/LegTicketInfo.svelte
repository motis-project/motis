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
		leg
	}: {
		fareSelection: FareSelection;
		leg: Leg;
	} = $props();

	const getLegProducts = (
		feedFares: FeedFares,
		option: FareOption,
		feedFareLegIndex: number
	): FareProduct[] => getProducts(feedFares, option.effectiveFareLegProducts[feedFareLegIndex]);

	const getPickedProducts = (
		feedFares: FeedFares,
		profiles: FareProfile[],
		feedFareLegIndex: number,
		productKind: 'legProduct' | 'transferProduct'
	): FareProduct[] =>
		getProducts(
			feedFares,
			profiles.flatMap((p) => p.pickedProducts[feedFareLegIndex][productKind] ?? [])
		);

	const getTickets = (fareLeg: FareLeg, profiles: FareProfile[]) => {
		const { feedFares, option, transfer, feedFareLegIndex, positionInTransfer } = fareLeg;
		const firstLegCovered = option.coveredFareLegs.includes(transfer.effectiveFareLegIndices[0]);
		const firstProducts = firstLegCovered
			? getPickedProducts(
					feedFares,
					profiles,
					transfer.effectiveFareLegIndices[1],
					'transferProduct'
				)
			: getPickedProducts(feedFares, profiles, transfer.effectiveFareLegIndices[0], 'legProduct');
		const covered = option.coveredFareLegs.includes(feedFareLegIndex);
		const isFirstLegOfTransfer = positionInTransfer === 0;
		const transferProducts =
			isFirstLegOfTransfer || (positionInTransfer === 1 && firstLegCovered)
				? []
				: getPickedProducts(feedFares, profiles, feedFareLegIndex, 'transferProduct');
		return {
			products: isFirstLegOfTransfer
				? firstProducts
				: getPickedProducts(feedFares, profiles, feedFareLegIndex, 'legProduct'),
			alternativeProducts: covered ? [] : getLegProducts(feedFares, option, feedFareLegIndex),
			transferProducts,
			coveredByPreviousTicket:
				!isFirstLegOfTransfer && covered && transferProducts.length === 0
					? firstProducts
					: undefined
		};
	};

	const info = $derived.by(() => {
		const fareLeg = fareSelection.getFareLeg(leg);
		if (!fareLeg) {
			return undefined;
		}
		const productFilter = fareSelection.getProductFilter(fareLeg.feedFaresIndex);
		const tickets = getTickets(fareLeg, fareSelection.getSelectedProfiles(fareLeg.feedFaresIndex));
		if (fareLeg.isJoinedWithPreviousLeg) {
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
