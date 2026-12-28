<script lang="ts">
	import { ChevronDown, ChevronUp } from '@lucide/svelte';
	import type { FareMedia, FareProduct } from '@motis-project/motis-client';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import { deduplicate, formatAmount, formatPrice, getMediaName } from '$lib/fares';
	import { t } from '$lib/i18n/translation';

	const {
		products,
		alternativeProducts,
		coveredByPreviousTicket
	}: {
		products: FareProduct[];
		alternativeProducts: FareProduct[];
		coveredByPreviousTicket: FareProduct[] | undefined;
	} = $props();

	let expanded = $state(false);

	const coveredByPreviousTicketMedia = $derived(
		deduplicate(
			(coveredByPreviousTicket ?? []).flatMap((p) => (p.media ? [p.media] : [])),
			getMediaName
		)
	);
	const moreLabel = $derived.by(() => {
		if (alternativeProducts.length === 0) {
			return '';
		}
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
	});
</script>

{#snippet card(name: string, media: FareMedia[], price: string)}
	<div class="flex items-center gap-4 rounded-xl bg-muted px-4 py-3 text-sm">
		<div class="min-w-0 grow">
			<div class="flex items-center justify-between gap-4">
				<div class="flex min-w-0 flex-col gap-0.5">
					<div class="font-medium leading-snug">{name}</div>
					<span class="flex flex-wrap gap-x-4 leading-snug text-muted-foreground">
						{#each media as m (getMediaName(m))}
							<FareMediaLabel media={m} />
						{/each}
					</span>
				</div>
				<span class="shrink-0 font-bold tabular-nums">{price}</span>
			</div>
		</div>
	</div>
{/snippet}

{#snippet productCard(product: FareProduct)}
	{@render card(
		product.name,
		product.media ? [product.media] : [],
		formatPrice(product.amount, product.currency)
	)}
{/snippet}

{#if coveredByPreviousTicket !== undefined || products.length > 0}
	<div class="pr-6 my-8 flex flex-col gap-2">
		{#if coveredByPreviousTicket !== undefined}
			{@render card(t.includedInTicket, coveredByPreviousTicketMedia, '')}
		{/if}
		{#each products as product, i (i)}
			{@render productCard(product)}
		{/each}
		{#if alternativeProducts.length > 0}
			<button
				type="button"
				class="flex items-center justify-between gap-4 rounded-xl bg-muted px-4 py-2.5 text-left text-sm text-muted-foreground"
				onclick={() => (expanded = !expanded)}
			>
				{#if expanded}
					{t.showFewerTickets}
					<ChevronUp class="size-4 shrink-0" />
				{:else}
					{moreLabel}
					<ChevronDown class="size-4 shrink-0" />
				{/if}
			</button>
			{#if expanded}
				{#each alternativeProducts as product, i (i)}
					{@render productCard(product)}
				{/each}
			{/if}
		{/if}
	</div>
{/if}
