<script lang="ts">
	import { ApiError } from '$lib/createApiQuery';
	import ErrorMessage from '$lib/ErrorMessage.svelte';
	import { t } from '$lib/i18n/translation';

	let { error, title = t.requestFailed }: { error: Error; title?: string } = $props();
</script>

{#if error instanceof ApiError}
	<ErrorMessage message={error.serverMessage ?? t.requestFailed} status={error.status} {title} />
{:else}
	<ErrorMessage message={t.networkError} {title} />
{/if}
