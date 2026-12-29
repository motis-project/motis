<script lang="ts">
	import { ChevronDown, ChevronUp } from '@lucide/svelte';
	import type { FareMedia, FareProduct, Leg } from '@motis-project/motis-client';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import { formatAmount, formatPrice, getProducts } from '$lib/fares';
	import type { FareSelection } from '$lib/fareSelection.svelte';
	import { t } from '$lib/i18n/translation';

	const { fareSelection, leg }: { fareSelection: FareSelection; leg: Leg } = $props();

	let expanded = $state(false);

	const tickets = $derived.by(() => {
		const { feedFaresIndex, effectiveFareLegIndex } = leg;
		if (feedFaresIndex === undefined || effectiveFareLegIndex === undefined) {
			return undefined;
		}
		const feedFares = fareSelection.feedFares[feedFaresIndex];
		const profile = fareSelection.selectedFareRows[feedFaresIndex]?.profile;
		if (feedFares === undefined || profile === undefined) {
			return undefined;
		}
		// This leg and the previous transit leg are the same effective fare leg
		// (joined by a leg join rule, or interlined with the previous leg).
		const firstLegOfFareLeg = fareSelection.itinerary.legs.find(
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
	});

	const getMoreLabel = (alternativeProducts: FareProduct[]) => {
		const cheapest = alternativeProducts[0];
		const priciest = alternativeProducts[alternativeProducts.length - 1];
		const min = formatAmount(cheapest.amount, cheapest.currency);
		const max = formatAmount(priciest.amount, priciest.currency);
		return alternativeProducts.length === 1
			? t.oneMoreTicket.replace('{min}', min)
			: t.moreTickets
					.replace('{n}', String(alternativeProducts.length))
					.replace('{min}', min)
					.replace('{max}', max);
	};
</script>

{#snippet card(name: string, media: FareMedia | undefined, price: string)}
	<div class="flex items-center gap-4 rounded-xl bg-muted px-4 py-3 text-sm">
		<div class="min-w-0 grow">
			<div class="flex items-center justify-between gap-4">
				<div class="flex min-w-0 flex-col gap-0.5">
					<div class="font-medium leading-snug">{name}</div>
					<span class="flex flex-wrap gap-x-4 leading-snug text-muted-foreground">
						{#if media}
							<FareMediaLabel {media} />
						{/if}
					</span>
				</div>
				<span class="shrink-0 font-bold tabular-nums">{price}</span>
			</div>
		</div>
	</div>
{/snippet}

{#snippet productCard(product: FareProduct)}
	{@render card(product.name, product.media, formatPrice(product.amount, product.currency))}
{/snippet}

{#if tickets && (tickets.isIncludedInTicket || tickets.products.length > 0)}
	<div class="pr-6 my-8 flex flex-col gap-2">
		{#if tickets.isIncludedInTicket}
			{@render card(t.includedInTicket, undefined, '')}
		{/if}
		{#each tickets.products as product, i (i)}
			{@render productCard(product)}
		{/each}
		{#if tickets.alternativeProducts.length > 0}
			<button
				type="button"
				class="flex items-center justify-between gap-4 rounded-xl bg-muted px-4 py-2.5 text-left text-sm text-muted-foreground"
				onclick={() => (expanded = !expanded)}
			>
				{#if expanded}
					{t.showFewerTickets}
					<ChevronUp class="size-4 shrink-0" />
				{:else}
					{getMoreLabel(tickets.alternativeProducts)}
					<ChevronDown class="size-4 shrink-0" />
				{/if}
			</button>
			{#if expanded}
				{#each tickets.alternativeProducts as product, i (i)}
					{@render productCard(product)}
				{/each}
			{/if}
		{/if}
	</div>
{/if}
