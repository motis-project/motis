<script lang="ts">
	import { LoaderCircle } from '@lucide/svelte';
	import { cn } from '$lib/utils';

	let { class: className }: { class?: string } = $props();
</script>

<div class="flex items-center justify-center w-full">
	<LoaderCircle class={cn('animate-spin w-12 h-12', className)} />
</div>
