<script lang="ts">
	import { ExternalLink } from '@lucide/svelte';
	import type { FareMedia, FareProfile, FeedFares } from '@motis-project/motis-client';
	import * as Select from '$lib/components/ui/select';
	import FareMediaLabel from '$lib/FareMediaLabel.svelte';
	import {
		deduplicate,
		formatPrice,
		formatSums,
		getMediaName,
		getProducts,
		hasLegsWithoutFares
	} from '$lib/fares';
	import type { FareSelection } from '$lib/fareSelection.svelte';
	import { language, t } from '$lib/i18n/translation';

	const { fareSelection }: { fareSelection: FareSelection } = $props();

	const formatFeedFaresAgencies = (feedFaresIndex: number): string =>
		new Intl.ListFormat(language, { style: 'long', type: 'conjunction' }).format(
			deduplicate(
				fareSelection.itinerary.legs
					.filter((l) => l.feedFaresIndex === feedFaresIndex)
					.map((l) => l.agencyName ?? l.routeShortName ?? '')
					.filter((x) => x)
			)
		);

	const getAdditionalMedia = (feedFares: FeedFares, profile: FareProfile): FareMedia[] => {
		const profileMedia = profile.media;
		if (!profileMedia) {
			return [];
		}
		return deduplicate(
			getProducts(
				feedFares,
				profile.fareLegProducts.flatMap((fareLeg) => fareLeg.picked)
			)
				.flatMap((p) => (p.media ? [p.media] : []))
				.filter((m) => getMediaName(m) !== getMediaName(profileMedia)),
			getMediaName
		);
	};

	const setRiderCategoryName = (feedFaresIndex: number, riderCategoryName: string) => {
		fareSelection.selectedRiderCategoryNames[feedFaresIndex] = riderCategoryName;
		fareSelection.selectedFareRowIndices[feedFaresIndex] = 0;
	};

	const total = $derived.by((): { sum: string; isPartial: boolean } | undefined => {
		const hasLegsWithoutFareData = hasLegsWithoutFares(fareSelection.itinerary);
		const sum = formatSums(fareSelection.selectedFareRows.filter((r) => r !== undefined));
		if (sum === undefined || (fareSelection.feedFares.length < 2 && !hasLegsWithoutFareData)) {
			return undefined;
		}
		return {
			sum,
			isPartial:
				hasLegsWithoutFareData || fareSelection.selectedFareRows.some((r) => r?.isPartial ?? true)
		};
	});
</script>

{#snippet price(amount: string, isPartial: boolean)}
	<span class="shrink-0 tabular-nums">
		<span class:font-bold={!isPartial}>{amount}</span>
		{#if isPartial}
			<span class="text-muted-foreground">· {t.partialPrice}</span>
		{/if}
	</span>
{/snippet}

{#snippet riderCategorySelect(feedFaresIndex: number)}
	{@const riderCategories = fareSelection.riderCategoryChoices[feedFaresIndex].riderCategories}
	{@const riderCategoryName = fareSelection.selectedRiderCategoryNames[feedFaresIndex]}
	{#if riderCategories.length > 1}
		{@const eligibilityUrl = riderCategories.find(
			(c) => c.riderCategoryName === riderCategoryName
		)?.eligibilityUrl}
		<span class="flex min-w-0 items-center gap-1 text-sm">
			<span class="text-muted-foreground">{t.faresFor}</span>
			<Select.Root
				type="single"
				value={riderCategoryName}
				onValueChange={(v) => setRiderCategoryName(feedFaresIndex, v)}
				items={riderCategories.map(({ riderCategoryName: c }) => ({ value: c, label: c }))}
			>
				<Select.Trigger class="h-auto w-auto min-w-0 gap-1 border-0 px-1 py-0 shadow-none">
					<span class="truncate">{riderCategoryName}</span>
				</Select.Trigger>
				<Select.Content align="end">
					{#each riderCategories as { riderCategoryName: c } (c)}
						<Select.Item value={c} label={c}>{c}</Select.Item>
					{/each}
				</Select.Content>
			</Select.Root>
			{#if eligibilityUrl}
				<a
					href={eligibilityUrl}
					target="_blank"
					rel="noopener noreferrer"
					class="shrink-0 text-muted-foreground"
					title={t.eligibility}
					aria-label={t.eligibility}
				>
					<ExternalLink class="size-3.5" />
				</a>
			{/if}
		</span>
	{/if}
{/snippet}

{#if fareSelection.fareRows.some((feedFareRows) => feedFareRows.length > 0)}
	<div class="mt-8 border-t pt-6">
		<div class="mb-3 flex items-center justify-between gap-4">
			<span class="shrink-0 whitespace-nowrap font-bold">{t.fareOptions}</span>
			{#if fareSelection.feedFares.length === 1}
				{@render riderCategorySelect(0)}
			{/if}
		</div>
		<div class="flex flex-col gap-4">
			{#each fareSelection.fareRows as feedFareRows, feedFaresIndex (feedFaresIndex)}
				{#if feedFareRows.length > 0}
					{@const agencies = formatFeedFaresAgencies(feedFaresIndex)}
					<div class="flex flex-col gap-1">
						{#if fareSelection.feedFares.length > 1}
							<div class="flex items-center justify-between gap-4 px-1">
								<span class="min-w-0 truncate text-sm font-medium">
									{agencies}
								</span>
								{@render riderCategorySelect(feedFaresIndex)}
							</div>
						{/if}
						<div class="flex flex-col gap-1 rounded-xl bg-muted p-2">
							{#each feedFareRows as fareRow, fareRowIndex (fareRowIndex)}
								{@const isSelected =
									fareRowIndex === fareSelection.selectedFareRowIndices[feedFaresIndex]}
								<button
									type="button"
									class="flex items-center justify-between gap-4 rounded-lg px-2 py-1.5 text-left text-sm"
									class:ring-2={isSelected}
									class:ring-blue-600={isSelected}
									onclick={() =>
										(fareSelection.selectedFareRowIndices[feedFaresIndex] = fareRowIndex)}
								>
									<span class="flex flex-wrap items-center gap-x-2">
										{#if fareRow.profile.media}
											<FareMediaLabel media={fareRow.profile.media} />
										{:else}
											{agencies}
										{/if}
										{#each getAdditionalMedia(fareSelection.feedFares[feedFaresIndex], fareRow.profile) as m (getMediaName(m))}
											<span class="inline-flex items-center gap-2">
												+ <FareMediaLabel media={m} />
											</span>
										{/each}
									</span>
									{@render price(formatPrice(fareRow.amount, fareRow.currency), fareRow.isPartial)}
								</button>
							{/each}
						</div>
					</div>
				{/if}
			{/each}
			{#if total}
				<div class="flex items-center justify-between gap-4 px-3 text-sm">
					<span class="font-bold">{t.fareTotal}</span>
					{@render price(total.sum, total.isPartial)}
				</div>
			{/if}
		</div>
	</div>
{/if}
