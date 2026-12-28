<script lang="ts">
	import type { FareProduct, FareProfile, FeedFares, Leg } from '@motis-project/motis-client';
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

	const getPreviousTicket = (
		feedFares: FeedFares,
		profile: FareProfile,
		effectiveFareLegIndex: number
	): FareProduct[] => {
		for (let i = effectiveFareLegIndex - 1; i >= 0; --i) {
			const ticket = getProducts(feedFares, profile.fareLegProducts[i].picked);
			if (ticket.length > 0) {
				return ticket;
			}
		}
		return [];
	};

	const getTickets = (fareLeg: FareLeg) => {
		const { feedFares, profile, effectiveFareLegIndex } = fareLeg;
		const fareLegProducts = profile.fareLegProducts[effectiveFareLegIndex];
		const products = getProducts(feedFares, fareLegProducts.picked);
		return {
			products,
			alternativeProducts: getProducts(feedFares, fareLegProducts.alternatives),
			coveredByPreviousTicket:
				!fareLegProducts.unpriced && products.length === 0
					? getPreviousTicket(feedFares, profile, effectiveFareLegIndex)
					: undefined
		};
	};

	const info = $derived.by(() => {
		const fareLeg = fareSelection.getFareLeg(leg);
		if (!fareLeg) {
			return undefined;
		}
		const tickets = getTickets(fareLeg);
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
