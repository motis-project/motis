<script lang="ts">
	import { ArrowLeftRight, ChevronDown, ChevronUp } from '@lucide/svelte';
	import type { FareMedia, FareProduct } from '@motis-project/motis-client';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import {
		filterProducts,
		formatAmount,
		formatPrice,
		mediaName,
		unique,
		type Profile
	} from '$lib/fares';
	import { t } from '$lib/i18n/translation';

	const {
		products,
		transferProducts,
		coveredByPreviousTicket,
		profile
	}: {
		products: FareProduct[];
		transferProducts: FareProduct[];
		coveredByPreviousTicket: FareProduct[] | undefined;
		profile: Profile;
	} = $props();

	const filtered = (list: FareProduct[]) => filterProducts(list, profile);

	type Line = { media: FareMedia[]; price: string; amount: number };
	type Group = { id: string; name: string; currency: string; lines: Line[]; minAmount: number };

	let expanded = $state(false);

	const groupByProduct = (list: FareProduct[]): Group[] => {
		const groups: Group[] = [];
		for (const product of filtered(list)) {
			let group = groups.find((x) => x.id === product.id);
			if (!group) {
				group = {
					id: product.id,
					name: product.name,
					currency: product.currency,
					lines: [],
					minAmount: product.amount
				};
				groups.push(group);
			}
			group.minAmount = Math.min(group.minAmount, product.amount);
			const price = formatPrice(product.amount, product.currency);
			let line = group.lines.find((x) => x.price === price);
			if (!line) {
				line = { media: [], price, amount: product.amount };
				group.lines.push(line);
			}
			if (product.media) {
				line.media = unique([...line.media, product.media], mediaName);
			}
		}
		for (const group of groups) {
			group.lines.sort((a, b) => a.amount - b.amount);
			if (group.lines.length > 1) {
				group.lines = group.lines.flatMap((line) =>
					line.media.length > 1 ? line.media.map((m) => ({ ...line, media: [m] })) : [line]
				);
			}
		}
		return groups.sort((a, b) => a.minAmount - b.minAmount);
	};

	const productGroups = $derived(groupByProduct(products));
	const transferGroups = $derived(groupByProduct(transferProducts));
	const coveredByPreviousTicketMedia = $derived(
		unique(
			filtered(coveredByPreviousTicket ?? []).flatMap((p) => (p.media ? [p.media] : [])),
			mediaName
		)
	);
	const moreGroups = $derived(productGroups.slice(1));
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

{#snippet media(l: Line)}
	<span class="flex flex-wrap gap-x-4 leading-snug text-muted-foreground">
		{#each l.media as m (mediaName(m))}
			<FareMediaLabel media={m} />
		{/each}
	</span>
{/snippet}

{#snippet card(group: Pick<Group, 'name' | 'lines'>, isTransfer: boolean)}
	<div class="flex items-center gap-4 rounded-xl bg-muted px-4 py-3 text-sm">
		{#if isTransfer}
			<ArrowLeftRight class="size-4 shrink-0" />
		{/if}
		<div class="min-w-0 grow">
			{#if group.lines.length === 1}
				<div class="flex items-center justify-between gap-4">
					<div class="flex min-w-0 flex-col gap-0.5">
						<div class="font-medium leading-snug">{group.name}</div>
						{@render media(group.lines[0])}
					</div>
					<span class="shrink-0 font-bold tabular-nums">{group.lines[0].price}</span>
				</div>
			{:else}
				<div class="font-medium leading-snug">{group.name}</div>
				{#each group.lines as line, j (j)}
					<div class="flex items-baseline justify-between gap-4">
						{@render media(line)}
						<span class="shrink-0 font-bold leading-snug tabular-nums">{line.price}</span>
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
					lines: [{ media: coveredByPreviousTicketMedia, price: '', amount: 0 }]
				},
				true
			)}
		{/if}
		{#each transferGroups as group (group.id)}
			{@render card(group, true)}
		{/each}
		{#each productGroups.slice(0, 1) as group (group.id)}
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
