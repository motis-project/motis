<script lang="ts">
	import type { FareMedia } from '@motis-project/motis-client';
	import { mediaIcon, mediaName } from '$lib/fares';

	const { media }: { media: FareMedia } = $props();

	const Icon = $derived(mediaIcon(media));
</script>

<span class="inline-flex items-center gap-1.5">
	<Icon class="size-[1em] shrink-0" />
	{mediaName(media)}
</span>
