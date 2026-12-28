<script lang="ts">
	import { ArrowLeftRight, ChevronDown, ChevronUp } from '@lucide/svelte';
	import type { FareMedia, FareProduct } from '@motis-project/motis-client';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import {
		deduplicate,
		filterProducts,
		formatAmount,
		formatPrice,
		getMediaName,
		type ProductFilter
	} from '$lib/fares';
	import { t } from '$lib/i18n/translation';

	const {
		products,
		alternativeProducts,
		transferProducts,
		coveredByPreviousTicket,
		productFilter
	}: {
		products: FareProduct[];
		alternativeProducts: FareProduct[];
		transferProducts: FareProduct[];
		coveredByPreviousTicket: FareProduct[] | undefined;
		productFilter: ProductFilter;
	} = $props();

	type ProductPrice = { media: FareMedia[]; price: string; amount: number };
	type ProductGroup = {
		id: string;
		name: string;
		currency: string;
		prices: ProductPrice[];
		minAmount: number;
	};

	let expanded = $state(false);

	const groupByProduct = (list: FareProduct[]): ProductGroup[] => {
		const groups: ProductGroup[] = [];
		for (const product of list) {
			let group = groups.find((x) => x.id === product.id);
			if (!group) {
				group = {
					id: product.id,
					name: product.name,
					currency: product.currency,
					prices: [],
					minAmount: product.amount
				};
				groups.push(group);
			}
			group.minAmount = Math.min(group.minAmount, product.amount);
			const price = formatPrice(product.amount, product.currency);
			let productPrice = group.prices.find((x) => x.price === price);
			if (!productPrice) {
				productPrice = { media: [], price, amount: product.amount };
				group.prices.push(productPrice);
			}
			if (product.media) {
				productPrice.media = deduplicate([...productPrice.media, product.media], getMediaName);
			}
		}
		for (const group of groups) {
			group.prices.sort((a, b) => a.amount - b.amount);
			if (group.prices.length > 1) {
				group.prices = group.prices.flatMap((productPrice) =>
					productPrice.media.length > 1
						? productPrice.media.map((m) => ({ ...productPrice, media: [m] }))
						: [productPrice]
				);
			}
		}
		return groups.sort((a, b) => a.minAmount - b.minAmount);
	};

	const productGroups = $derived(groupByProduct(products));
	const transferGroups = $derived(groupByProduct(transferProducts));
	const coveredByPreviousTicketMedia = $derived(
		deduplicate(
			(coveredByPreviousTicket ?? []).flatMap((p) => (p.media ? [p.media] : [])),
			getMediaName
		)
	);
	const moreGroups = $derived(
		groupByProduct(filterProducts(alternativeProducts, productFilter)).filter(
			(group) => !productGroups.some((x) => x.id === group.id)
		)
	);
	const moreLabel = $derived.by(() => {
		if (moreGroups.length === 0) {
			return '';
		}
		const cheapest = moreGroups.reduce((a, b) => (b.minAmount < a.minAmount ? b : a));
		const priciest = moreGroups.reduce((a, b) => (b.minAmount > a.minAmount ? b : a));
		const min = formatAmount(cheapest.minAmount, cheapest.currency);
		const max = formatAmount(priciest.minAmount, priciest.currency);
		return moreGroups.length === 1
			? t.oneMoreTicket.replace('{min}', min)
			: t.moreTickets
					.replace('{n}', String(moreGroups.length))
					.replace('{min}', min)
					.replace('{max}', max);
	});
</script>

{#snippet media(productPrice: ProductPrice)}
	<span class="flex flex-wrap gap-x-4 leading-snug text-muted-foreground">
		{#each productPrice.media as m (getMediaName(m))}
			<FareMediaLabel media={m} />
		{/each}
	</span>
{/snippet}

{#snippet card(group: Pick<ProductGroup, 'name' | 'prices'>, isTransfer: boolean)}
	<div class="flex items-center gap-4 rounded-xl bg-muted px-4 py-3 text-sm">
		{#if isTransfer}
			<ArrowLeftRight class="size-4 shrink-0" />
		{/if}
		<div class="min-w-0 grow">
			{#if group.prices.length === 1}
				<div class="flex items-center justify-between gap-4">
					<div class="flex min-w-0 flex-col gap-0.5">
						<div class="font-medium leading-snug">{group.name}</div>
						{@render media(group.prices[0])}
					</div>
					<span class="shrink-0 font-bold tabular-nums">{group.prices[0].price}</span>
				</div>
			{:else}
				<div class="font-medium leading-snug">{group.name}</div>
				{#each group.prices as productPrice, j (j)}
					<div class="flex items-baseline justify-between gap-4">
						{@render media(productPrice)}
						<span class="shrink-0 font-bold leading-snug tabular-nums">{productPrice.price}</span>
					</div>
				{/each}
			{/if}
		</div>
	</div>
{/snippet}

{#if coveredByPreviousTicket !== undefined || transferGroups.length > 0 || productGroups.length > 0}
	<div class="pr-6 my-8 flex flex-col gap-2">
		{#if coveredByPreviousTicket !== undefined}
			{@render card(
				{
					name: t.includedInTicket,
					prices: [{ media: coveredByPreviousTicketMedia, price: '', amount: 0 }]
				},
				true
			)}
		{/if}
		{#each transferGroups as group (group.id)}
			{@render card(group, true)}
		{/each}
		{#each productGroups as group (group.id)}
			{@render card(group, false)}
		{/each}
		{#if moreGroups.length > 0}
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
				{#each moreGroups as group (group.id)}
					{@render card(group, false)}
				{/each}
			{/if}
		{/if}
	</div>
{/if}
