<script lang="ts">
	import * as Select from '$lib/components/ui/select';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import { formatList, formatPrice, formatUnpricedAgencies, getMediaName } from '$lib/fares';
	import type { FareOptionsBlock } from '$lib/fareSelection.svelte';
	import { t } from '$lib/i18n/translation';

	const {
		blocks,
		total,
		onSelect,
		onRiderCategoryName
	}: {
		blocks: FareOptionsBlock[];
		total: { sum: string; unpricedAgencies: string[] } | undefined;
		onSelect: (blockIndex: number, fareGroupIndex: number) => void;
		onRiderCategoryName: (blockIndex: number, name: string) => void;
	} = $props();
</script>

{#snippet riderCategorySelect(block: FareOptionsBlock, blockIndex: number)}
	{#if block.riderCategoryNames.length > 1}
		<span class="flex min-w-0 items-center gap-1 text-sm">
			<span class="text-muted-foreground">{t.faresFor}</span>
			<Select.Root
				type="single"
				value={block.riderCategoryName}
				onValueChange={(v) => onRiderCategoryName(blockIndex, v)}
				items={block.riderCategoryNames.map((c) => ({ value: c, label: c }))}
			>
				<Select.Trigger class="h-auto w-auto min-w-0 gap-1 border-0 px-1 py-0 shadow-none">
					<span class="truncate">{block.riderCategoryName}</span>
				</Select.Trigger>
				<Select.Content align="end">
					{#each block.riderCategoryNames as c (c)}
						<Select.Item value={c} label={c}>{c}</Select.Item>
					{/each}
				</Select.Content>
			</Select.Root>
		</span>
	{/if}
{/snippet}

{#if blocks.some((block) => block.fareGroups.length > 0)}
	<div class="mt-8 border-t pt-6">
		<div class="mb-3 flex items-center justify-between gap-4">
			<span class="shrink-0 whitespace-nowrap font-bold">{t.fareOptions}</span>
			{#if blocks.length === 1}
				{@render riderCategorySelect(blocks[0], 0)}
			{/if}
		</div>
		<div class="flex flex-col gap-4">
			{#each blocks as block, blockIndex (blockIndex)}
				{#if block.fareGroups.length > 0}
					<div class="flex flex-col gap-1">
						{#if blocks.length > 1}
							<div class="flex items-center justify-between gap-4 px-1">
								<span class="min-w-0 truncate text-sm font-medium">{block.title}</span>
								{@render riderCategorySelect(block, blockIndex)}
							</div>
						{/if}
						<div class="flex flex-col gap-1 rounded-xl bg-muted p-2">
							{#each block.fareGroups as fareGroup, fareGroupIndex (fareGroupIndex)}
								<button
									type="button"
									class="flex items-center justify-between gap-4 rounded-lg px-2 py-1.5 text-left text-sm"
									class:ring-2={fareGroupIndex === block.selected}
									class:ring-blue-600={fareGroupIndex === block.selected}
									onclick={() => onSelect(blockIndex, fareGroupIndex)}
								>
									<span class="flex flex-wrap items-center gap-x-2">
										<span class="flex flex-wrap gap-x-6">
											{#each fareGroup.media as m (getMediaName(m))}
												<FareMediaLabel media={m} />
											{:else}
												{formatList(fareGroup.pricedAgencies)}
											{/each}
										</span>
										{#each fareGroup.additionalMedia as m (getMediaName(m))}
											<span class="inline-flex items-center gap-2">
												+ <FareMediaLabel media={m} />
											</span>
										{/each}
									</span>
									<span class="shrink-0 tabular-nums">
										{#if fareGroup.unpricedAgencies.length === 0}
											<span class="font-bold">
												{formatPrice(fareGroup.amount, fareGroup.currency)}
											</span>
										{:else}
											{formatPrice(fareGroup.amount, fareGroup.currency)}
											<span class="text-muted-foreground">
												+ {formatUnpricedAgencies(fareGroup.unpricedAgencies)}
											</span>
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
					<span class="tabular-nums">
						<span class="font-bold">{total.sum}</span>
						{#if total.unpricedAgencies.length > 0}
							<span class="text-muted-foreground">
								+ {formatUnpricedAgencies(total.unpricedAgencies)}
							</span>
						{/if}
					</span>
				</div>
			{/if}
		</div>
	</div>
{/if}
