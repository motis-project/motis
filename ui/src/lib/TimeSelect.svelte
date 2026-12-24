<script lang="ts">
	import { tick } from 'svelte';
	import { RadioGroup } from 'bits-ui';
	import DateInput from '$lib/DateInput.svelte';
	import { language, t } from '$lib/i18n/translation';
	import { cn } from '$lib/utils';

	let {
		time = $bindable(),
		arriveBy = $bindable(),
		now = $bindable()
	}: {
		time: Date;
		arriveBy: boolean;
		now: boolean;
	} = $props();

	const modes = [
		{ value: 'now', label: t.now },
		{ value: 'departure', label: t.departure },
		{ value: 'arrival', label: t.arrival }
	];

	let ref = $state<HTMLElement | null>(null);
	const mode = $derived(now ? 'now' : arriveBy ? 'arrival' : 'departure');
	const formattedTime = $derived(
		time.toLocaleString(language, {
			day: '2-digit',
			month: '2-digit',
			year: '2-digit',
			hour: '2-digit',
			minute: '2-digit',
			hour12: false
		})
	);

	const showPicker = (input: HTMLInputElement | null | undefined) => {
		try {
			input?.showPicker();
		} catch {
			input?.focus();
		}
	};

	const setMode = async (v: string) => {
		const wasNow = now;
		now = v === 'now';
		arriveBy = v === 'arrival';
		if (wasNow || now) {
			time = new Date(Math.floor(Date.now() / 60000) * 60000);
		}
		if (wasNow && !now) {
			await tick();
			showPicker(ref?.querySelector('input'));
		}
	};
</script>

<RadioGroup.Root
	bind:ref
	bind:value={() => mode, setMode}
	class="flex h-11 min-w-0 flex-auto rounded-lg bg-muted p-1 text-xs sm:h-10 sm:text-sm"
>
	{#each modes as m (m.value)}
		{@const showTime = m.value === mode && !now}
		<div class={cn('relative flex min-w-0 flex-auto', now && 'sm:flex-1')}>
			<RadioGroup.Item
				value={m.value}
				class={cn(
					'flex w-full min-w-0 items-center justify-center gap-x-2 rounded-md border-2 border-transparent px-1 text-muted-foreground transition-colors [@media(hover:hover)]:hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring data-[state=checked]:border-blue-600 data-[state=checked]:bg-background data-[state=checked]:text-foreground data-[state=checked]:shadow-sm sm:px-3',
					showTime && 'flex-col leading-tight sm:flex-row'
				)}
			>
				<span class="truncate font-medium">{m.label}</span>
				{#if showTime}
					<span class="truncate tabular-nums">{formattedTime}</span>
				{/if}
			</RadioGroup.Item>
			{#if showTime}
				<div class="absolute inset-0 overflow-hidden">
					<DateInput
						bind:value={time}
						aria-label={`${m.label}: ${formattedTime}`}
						class="h-full w-full cursor-pointer text-base opacity-0"
						onclick={(e) => {
							if (matchMedia('(pointer: fine)').matches) {
								showPicker(e.currentTarget);
							}
						}}
					/>
				</div>
			{/if}
		</div>
	{/each}
</RadioGroup.Root>
