<script lang="ts">
	import type { FareProduct, Leg } from '@motis-project/motis-client';
	import LegFares from '$lib/LegFares.svelte';
	import { applies, coveredByTransfer, legProducts, shownProducts } from '$lib/fares';
	import type { FareSelection } from '$lib/fareSelection.svelte';
	import { t } from '$lib/i18n/translation';

	const {
		fares,
		prevTransitLeg: prev,
		leg: l
	}: {
		fares: FareSelection;
		prevTransitLeg: Leg | undefined;
		leg: Leg;
	} = $props();

	const info = $derived.by(() => {
		const fareLeg = fares.fareLeg(l);
		if (!fareLeg) {
			return undefined;
		}
		const { option, transfer, index, position } = fareLeg;
		const category = fares.legCategory(l);
		const media = fares.legMedia(l);
		const own = legProducts(option, index);
		const first = legProducts(option, transfer.effectiveFareLegIndices[0]);
		const freeAnyway =
			own.some((p) => p.amount === 0 && applies(p, category, undefined)) ||
			!first.some((p) => p.amount > 0 && applies(p, category, undefined));
		const same =
			prev?.fareSystemIndex === l.fareSystemIndex &&
			prev?.effectiveFareLegIndex === l.effectiveFareLegIndex;
		const covered = coveredByTransfer(fareLeg) && !freeAnyway;
		const atChange = !same && position !== 0;
		const transferProducts = atChange ? (transfer.transferProducts?.[position - 1] ?? []) : [];
		const freeTransfer = atChange && transferProducts.length === 0 && covered;
		const included = same || (position === 0 && covered);
		const products = same || covered ? [] : own;
		const visible = (list: FareProduct[]) => shownProducts(list, category, media).length > 0;
		return included || visible(products) || visible(transferProducts) || freeTransfer
			? {
					included,
					products,
					transferProducts,
					freeTransfer: freeTransfer ? first : undefined,
					category,
					media
				}
			: undefined;
	});
</script>

{#if info}
	<div class="pr-6 my-8 flex flex-col gap-2">
		{#if info.included}
			<span class="text-xs font-bold">{t.includedInTicket}</span>
		{:else}
			<LegFares
				products={info.products}
				transferProducts={info.transferProducts}
				freeTransferProducts={info.freeTransfer}
				category={info.category}
				allowedMedia={info.media}
			/>
		{/if}
	</div>
{/if}
