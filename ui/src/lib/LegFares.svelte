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
		freeTransferProducts,
		profile
	}: {
		products: FareProduct[];
		transferProducts: FareProduct[];
		freeTransferProducts: FareProduct[] | undefined;
		profile: Profile;
	} = $props();

	const shown = (list: FareProduct[]) => filterProducts(list, profile);

	type Line = { media: FareMedia[]; price: string; amount: number };
	type Group = { id: string; name: string; currency: string; lines: Line[]; min: number };

	let expanded = $state(false);

	const group = (list: FareProduct[]): Group[] => {
		const out: Group[] = [];
		for (const p of shown(list)) {
			let g = out.find((x) => x.id === p.id);
			if (!g) {
				g = { id: p.id, name: p.name, currency: p.currency, lines: [], min: p.amount };
				out.push(g);
			}
			g.min = Math.min(g.min, p.amount);
			const price = formatPrice(p.amount, p.currency);
			let l = g.lines.find((x) => x.price === price);
			if (!l) {
				l = { media: [], price, amount: p.amount };
				g.lines.push(l);
			}
			if (p.media) {
				l.media = unique([...l.media, p.media], mediaName);
			}
		}
		for (const g of out) {
			g.lines.sort((a, b) => a.amount - b.amount);
			if (g.lines.length > 1) {
				g.lines = g.lines.flatMap((l) =>
					l.media.length > 1 ? l.media.map((m) => ({ ...l, media: [m] })) : [l]
				);
			}
		}
		return out.sort((a, b) => a.min - b.min);
	};

	const groups = $derived(group(products));
	const transfers = $derived(group(transferProducts));
	const freeTransferMedia = $derived(
		unique(
			shown(freeTransferProducts ?? []).flatMap((p) => (p.media ? [p.media] : [])),
			mediaName
		)
	);
	const hidden = $derived(groups.slice(1));
	const moreLabel = $derived.by(() => {
		if (hidden.length === 0) {
			return '';
		}
		const cheapest = hidden.reduce((a, b) => (b.min < a.min ? b : a));
		const priciest = hidden.reduce((a, b) => (b.min > a.min ? b : a));
		const min = formatAmount(cheapest.min, cheapest.currency);
		const max = formatAmount(priciest.min, priciest.currency);
		return hidden.length === 1
			? t.oneMoreTicket.replace('{min}', min)
			: t.moreTickets
					.replace('{n}', String(hidden.length))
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

{#snippet card(g: Pick<Group, 'name' | 'lines'>, transfer: boolean)}
	<div class="flex items-center gap-4 rounded-xl bg-muted px-4 py-3 text-sm">
		{#if transfer}
			<ArrowLeftRight class="size-4 shrink-0" />
		{/if}
		<div class="min-w-0 grow">
			{#if g.lines.length === 1}
				<div class="flex items-center justify-between gap-4">
					<div class="flex min-w-0 flex-col gap-0.5">
						<div class="font-medium leading-snug">{g.name}</div>
						{@render media(g.lines[0])}
					</div>
					<span class="shrink-0 font-bold tabular-nums">{g.lines[0].price}</span>
				</div>
			{:else}
				<div class="font-medium leading-snug">{g.name}</div>
				{#each g.lines as l, j (j)}
					<div class="flex items-baseline justify-between gap-4">
						{@render media(l)}
						<span class="shrink-0 font-bold leading-snug tabular-nums">{l.price}</span>
					</div>
				{/each}
			{/if}
		</div>
	</div>
{/snippet}

<div class="flex flex-col gap-2">
	{#if freeTransferProducts !== undefined}
		{@render card(
			{
				name: t.freeTransfer,
				lines: [{ media: freeTransferMedia, price: t.free, amount: 0 }]
			},
			true
		)}
	{/if}
	{#each transfers as g (g.id)}
		{@render card(g, true)}
	{/each}
	{#each groups.slice(0, 1) as g (g.id)}
		{@render card(g, false)}
	{/each}
	{#if hidden.length > 0}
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
			{#each hidden as g (g.id)}
				{@render card(g, false)}
			{/each}
		{/if}
	{/if}
</div>
