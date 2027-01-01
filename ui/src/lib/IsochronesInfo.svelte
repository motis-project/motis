<script lang="ts">
	import { t } from '$lib/i18n/translation';
	import { LoaderCircle } from '@lucide/svelte';
	import ErrorMessage from '$lib/ErrorMessage.svelte';

	let {
		pending,
		empty,
		errorMessage,
		errorStatus
	}: {
		pending: boolean;
		empty: boolean;
		errorMessage?: string;
		errorStatus?: number;
	} = $props();
</script>

<div>
	{#if pending}
		<div class="flex items-center justify-center w-full">
			<LoaderCircle class="animate-spin w-12 h-12 m-4" />
		</div>
	{:else if errorMessage !== undefined}
		<ErrorMessage
			message={errorStatus === undefined ? t.isochrones.networkError : errorMessage}
			status={errorStatus}
			title={`${t.isochrones.title}: ${t.isochrones.requestFailed}`}
		/>
	{:else if empty}
		<ErrorMessage message={t.isochrones.noData} status={204} />
	{/if}
</div>
