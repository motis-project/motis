<script lang="ts">
	import type { FareProduct, FareProfile, FeedFares, Leg } from '@motis-project/motis-client';
	import { filterProducts, getProducts } from '$lib/fares';
	import LegFares from '$lib/LegFares.svelte';
	import type { FareLeg, FareSelection } from '$lib/fareSelection.svelte';

	const {
		fareSelection,
		leg
	}: {
		fareSelection: FareSelection;
		leg: Leg;
	} = $props();

	const getPickedProducts = (
		feedFares: FeedFares,
		profiles: FareProfile[],
		effectiveFareLegIndex: number
	): FareProduct[] =>
		getProducts(
			feedFares,
			profiles.flatMap((p) => p.pickedProducts[effectiveFareLegIndex].products)
		);

	const getPreviousTicket = (
		feedFares: FeedFares,
		profiles: FareProfile[],
		effectiveFareLegIndex: number
	): FareProduct[] => {
		for (let i = effectiveFareLegIndex - 1; i >= 0; --i) {
			const ticket = getPickedProducts(feedFares, profiles, i);
			if (ticket.length > 0) {
				return ticket;
			}
		}
		return [];
	};

	const getTickets = (fareLeg: FareLeg) => {
		const { feedFares, option, profiles, productFilter, effectiveFareLegIndex } = fareLeg;
		const products = getPickedProducts(feedFares, profiles, effectiveFareLegIndex);
		const covered = option.coveredEffectiveFareLegs.includes(effectiveFareLegIndex);
		return {
			products,
			alternativeProducts: covered
				? []
				: filterProducts(
						getProducts(feedFares, option.effectiveFareLegProducts[effectiveFareLegIndex]),
						productFilter
					),
			coveredByPreviousTicket:
				covered && products.length === 0
					? getPreviousTicket(feedFares, profiles, effectiveFareLegIndex)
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
