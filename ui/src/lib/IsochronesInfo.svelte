<script lang="ts">
	import { LoaderCircle } from '@lucide/svelte';
	import type { CreateQueryResult } from '@tanstack/svelte-query';
	import { Card } from '$lib/components/ui/card';
	import ApiErrorMessage from '$lib/ApiErrorMessage.svelte';
	import ErrorMessage from '$lib/ErrorMessage.svelte';
	import { t } from '$lib/i18n/translation';
	import Control from '$lib/map/Control.svelte';
	import type { IsochronesPos } from '$lib/map/IsochronesShared';

	let { request }: { request: CreateQueryResult<IsochronesPos[]> } = $props();

	const empty = $derived(request.isSuccess && request.data.length === 0);
</script>

{#if request.isFetching || request.isError || empty}
	<Control class="min-h-0 md:mb-2">
		<Card class="w-[520px] overflow-y-auto overflow-x-hidden bg-background rounded-lg">
			{#if request.isFetching}
				<div class="flex items-center justify-center w-full">
					<LoaderCircle class="animate-spin w-12 h-12 m-4" />
				</div>
			{:else if request.error}
				<ApiErrorMessage
					error={request.error}
					title={`${t.isochrones.title}: ${t.requestFailed}`}
				/>
			{:else}
				<ErrorMessage message={t.isochrones.noData} title={t.noResults} />
			{/if}
		</Card>
	</Control>
{/if}
