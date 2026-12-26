<script lang="ts">
	import { ArrowLeftRight, ChevronDown, ChevronUp } from '@lucide/svelte';
	import type { FareMedia, FareProduct } from '@motis-project/motis-client';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import { formatAmount, mediaName, shownProducts } from '$lib/fares';
	import { t } from '$lib/i18n/translation';

	const {
		products,
		transferProducts,
		freeTransferProducts,
		category,
		allowedMedia
	}: {
		products: FareProduct[];
		transferProducts: FareProduct[];
		freeTransferProducts: FareProduct[] | undefined;
		category: string | undefined;
		allowedMedia: string[] | undefined;
	} = $props();

	const shown = (list: FareProduct[]) => shownProducts(list, category, allowedMedia);

	type Line = { media: FareMedia[]; price: string; amount: number };
	type Group = { name: string; lines: Line[]; min: number };

	let expanded = $state(false);

	const group = (list: FareProduct[]): Group[] => {
		const out: Group[] = [];
		for (const p of shown(list)) {
			let g = out.find((x) => x.name === p.name);
			if (!g) {
				g = { name: p.name, lines: [], min: p.amount };
				out.push(g);
			}
			g.min = Math.min(g.min, p.amount);
			const price = p.amount === 0 ? t.free : formatAmount(p.amount, p.currency);
			let l = g.lines.find((x) => x.price === price);
			if (!l) {
				l = { media: [], price, amount: p.amount };
				g.lines.push(l);
			}
			if (p.media && !l.media.some((m) => mediaName(m) === mediaName(p.media!))) {
				l.media.push(p.media);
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
	const freeTransferMedia = $derived.by(() => {
		const media: FareMedia[] = [];
		for (const p of shown(freeTransferProducts ?? [])) {
			if (p.media && !media.some((m) => mediaName(m) === mediaName(p.media!))) {
				media.push(p.media);
			}
		}
		return media;
	});
	const hidden = $derived(groups.slice(1));
	const currency = $derived(products[0]?.currency ?? 'USD');
	const moreLabel = $derived.by(() => {
		if (hidden.length === 0) {
			return '';
		}
		const prices = hidden.map((g) => g.min);
		const min = formatAmount(Math.min(...prices), currency);
		const max = formatAmount(Math.max(...prices), currency);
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

{#snippet card(g: Group, transfer: boolean)}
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
				lines: [{ media: freeTransferMedia, price: t.free, amount: 0 }],
				min: 0
			},
			true
		)}
	{/if}
	{#each transfers as g (g.name)}
		{@render card(g, true)}
	{/each}
	{#each groups.slice(0, 1) as g (g.name)}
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
			{#each hidden as g (g.name)}
				{@render card(g, false)}
			{/each}
		{/if}
	{/if}
</div>
