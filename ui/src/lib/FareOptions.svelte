<script lang="ts">
	import * as Select from '$lib/components/ui/select';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import {
		formatList,
		formatPrice,
		mediaName,
		type FareLine,
		type FareOptionsBlock
	} from '$lib/fares';
	import { t } from '$lib/i18n/translation';

	const {
		blocks,
		total,
		onSelect,
		onRiderCategoryName
	}: {
		blocks: FareOptionsBlock[];
		total: string | undefined;
		onSelect: (block: number, i: number) => void;
		onRiderCategoryName: (block: number, name: string) => void;
	} = $props();

	const missingLabel = (missing: string[]) =>
		missing.length > 1
			? `${missing[0]} ${t.andMore.replace('{n}', String(missing.length - 1))}`
			: missing[0];

	const price = (l: FareLine) =>
		l.amount === undefined || !l.currency ? '' : formatPrice(l.amount, l.currency);
</script>

{#snippet riderCategorySelect(b: FareOptionsBlock, bi: number)}
	{#if b.riderCategoryNames.length > 1}
		<span class="flex min-w-0 items-center gap-1 text-sm">
			<span class="text-muted-foreground">{t.faresFor}</span>
			<Select.Root
				type="single"
				value={b.riderCategoryName}
				onValueChange={(v) => onRiderCategoryName(bi, v)}
				items={b.riderCategoryNames.map((c) => ({ value: c, label: c }))}
			>
				<Select.Trigger class="h-auto w-auto min-w-0 gap-1 border-0 px-1 py-0 shadow-none">
					<span class="truncate">{b.riderCategoryName}</span>
				</Select.Trigger>
				<Select.Content align="end">
					{#each b.riderCategoryNames as c (c)}
						<Select.Item value={c} label={c}>{c}</Select.Item>
					{/each}
				</Select.Content>
			</Select.Root>
		</span>
	{/if}
{/snippet}

{#if blocks.some((b) => b.lines.length > 0)}
	<div class="mt-8 border-t pt-6">
		<div class="mb-3 flex items-center justify-between gap-4">
			<span class="shrink-0 whitespace-nowrap font-bold">{t.fareOptions}</span>
			{#if blocks.length === 1}
				{@render riderCategorySelect(blocks[0], 0)}
			{/if}
		</div>
		<div class="flex flex-col gap-4">
			{#each blocks as b, bi (bi)}
				{#if b.lines.length > 0}
					<div class="flex flex-col gap-1">
						{#if blocks.length > 1}
							<div class="flex items-center justify-between gap-4 px-1">
								<span class="min-w-0 truncate text-sm font-medium">{b.title}</span>
								{@render riderCategorySelect(b, bi)}
							</div>
						{/if}
						<div class="flex flex-col gap-1 rounded-xl bg-muted p-2">
							{#each b.lines as line, i (i)}
								<button
									type="button"
									class="flex items-center justify-between gap-4 rounded-lg px-2 py-1.5 text-left text-sm"
									class:ring-2={i === b.selected}
									class:ring-blue-600={i === b.selected}
									onclick={() => onSelect(bi, i)}
								>
									<span class="flex flex-wrap items-center gap-x-2">
										<span class="flex flex-wrap gap-x-6">
											{#each line.media as m (mediaName(m))}
												<FareMediaLabel media={m} />
											{:else}
												{formatList(line.covered)}
											{/each}
										</span>
										{#each line.extra as m (mediaName(m))}
											<span class="inline-flex items-center gap-2">
												+ <FareMediaLabel media={m} />
											</span>
										{/each}
									</span>
									<span class="shrink-0 tabular-nums">
										{#if line.missing.length === 0}
											<span class="font-bold">{price(line)}</span>
										{:else}
											{price(line)}
											<span class="text-muted-foreground">+ {missingLabel(line.missing)}</span>
										{/if}
									</span>
								</button>
							{/each}
						</div>
					</div>
				{/if}
			{/each}
			{#if total}
				<div class="flex items-center justify-between gap-4 px-3 text-sm">
					<span class="font-bold">{t.fareTotal}</span>
					<span class="font-bold tabular-nums">{total}</span>
				</div>
			{/if}
		</div>
	</div>
{/if}
