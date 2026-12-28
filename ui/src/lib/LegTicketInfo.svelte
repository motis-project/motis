<script lang="ts">
	import type {
		FareOption,
		FareProduct,
		FareProfile,
		FeedFares,
		Leg
	} from '@motis-project/motis-client';
	import { filterProducts, getProducts, type ProductFilter } from '$lib/fares';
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
		feedFareLegIndex: number
	): FareProduct[] =>
		getProducts(
			feedFares,
			profiles.flatMap((p) => p.pickedProducts[feedFareLegIndex].products)
		);

	const getPreviousTicket = (
		feedFares: FeedFares,
		profiles: FareProfile[],
		feedFareLegIndex: number
	): FareProduct[] => {
		for (let i = feedFareLegIndex - 1; i >= 0; --i) {
			const ticket = getPickedProducts(feedFares, profiles, i);
			if (ticket.length > 0) {
				return ticket;
			}
		}
		return [];
	};

	const getTickets = (fareLeg: FareLeg, profiles: FareProfile[], productFilter: ProductFilter) => {
		const { feedFares, option, feedFareLegIndex } = fareLeg;
		const products = getPickedProducts(feedFares, profiles, feedFareLegIndex);
		const covered = option.coveredFareLegs.includes(feedFareLegIndex);
		return {
			products,
			alternativeProducts: covered
				? []
				: filterProducts(getLegProducts(feedFares, option, feedFareLegIndex), productFilter),
			coveredByPreviousTicket:
				covered && products.length === 0
					? getPreviousTicket(feedFares, profiles, feedFareLegIndex)
					: undefined
		};
	};

	const info = $derived.by(() => {
		const fareLeg = fareSelection.getFareLeg(leg);
		if (!fareLeg) {
			return undefined;
		}
		const tickets = getTickets(
			fareLeg,
			fareSelection.getSelectedProfiles(fareLeg.feedFaresIndex),
			fareSelection.getProductFilter(fareLeg.feedFaresIndex)
		);
		if (fareLeg.isJoinedWithPreviousLeg) {
			return {
				products: [],
				alternativeProducts: [],
				coveredByPreviousTicket: tickets.coveredByPreviousTicket ?? tickets.products
			};
		}
		return tickets;
	});
</script>

{#if info}
	<LegFares {...info} />
{/if}
