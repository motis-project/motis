<script lang="ts">
	import * as Select from '$lib/components/ui/select';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import { formatAmount, formatList, mediaName, type FareLine } from '$lib/fares';
	import { t } from '$lib/i18n/translation';

	const {
		lines,
		selected,
		category,
		categories,
		onSelect,
		onCategory
	}: {
		lines: FareLine[];
		selected: number;
		category: string | undefined;
		categories: string[];
		onSelect: (i: number) => void;
		onCategory: (c: string) => void;
	} = $props();

	const missingLabel = (missing: string[]) =>
		missing.length > 1
			? `${missing[0]} ${t.andMore.replace('{n}', String(missing.length - 1))}`
			: missing[0];

	const price = (l: FareLine) =>
		l.amount === undefined || !l.currency
			? ''
			: l.amount === 0
				? t.free
				: formatAmount(l.amount, l.currency);
</script>

{#if lines.length > 0}
	<div class="mt-8 border-t pt-6">
		<div class="mb-3 flex items-center justify-between gap-4">
			<span class="shrink-0 whitespace-nowrap font-bold">{t.fareOptions}</span>
			{#if categories.length > 1}
				<span class="flex min-w-0 items-center gap-1 text-sm">
					<span class="text-muted-foreground">{t.faresFor}</span>
					<Select.Root
						type="single"
						value={category}
						onValueChange={(v) => onCategory(v)}
						items={categories.map((c) => ({ value: c, label: c }))}
					>
						<Select.Trigger class="h-auto w-auto min-w-0 gap-1 border-0 px-1 py-0 shadow-none">
							<span class="truncate">{category}</span>
						</Select.Trigger>
						<Select.Content align="end">
							{#each categories as c (c)}
								<Select.Item value={c} label={c}>{c}</Select.Item>
							{/each}
						</Select.Content>
					</Select.Root>
				</span>
			{/if}
		</div>
		<div class="flex flex-col gap-1 rounded-xl bg-muted p-2">
			{#each lines as line, i (i)}
				<button
					type="button"
					class="flex items-center justify-between gap-4 rounded-lg px-2 py-1.5 text-left text-sm"
					class:ring-2={i === selected}
					class:ring-blue-600={i === selected}
					onclick={() => onSelect(i)}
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
							<span class="inline-flex items-center gap-2">+ <FareMediaLabel media={m} /></span>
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
