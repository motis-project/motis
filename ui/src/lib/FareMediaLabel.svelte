<script lang="ts">
	import { Banknote, CreditCard, Nfc, Smartphone, Ticket } from '@lucide/svelte';
	import type { FareMedia } from '@motis-project/motis-client';
	import { getMediaName } from '$lib/fares';

	const getMediaIcon = (m: FareMedia) => {
		switch (m.fareMediaType) {
			case 'TRANSIT_CARD':
				return CreditCard;
			case 'CONTACTLESS_EMV':
				return Nfc;
			case 'MOBILE_APP':
				return Smartphone;
			case 'PAPER_TICKET':
				return Ticket;
			default:
				return Banknote;
		}
	};

	const { media }: { media: FareMedia } = $props();

	const Icon = $derived(getMediaIcon(media));
</script>

<span class="inline-flex items-center gap-1.5">
	<Icon class="size-[1em] shrink-0" />
	{getMediaName(media)}
</span>
