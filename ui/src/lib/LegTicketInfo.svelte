<script lang="ts">
	import type { FareOption, FareProduct, Leg } from '@motis-project/motis-client';
	import LegFares from '$lib/LegFares.svelte';
	import { applies, filterProducts } from '$lib/fares';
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

	const legProducts = (option: FareOption, index: number): FareProduct[] =>
		option.effectiveFareLegProducts[index].flat();

	const info = $derived.by(() => {
		const fareLeg = fares.fareLeg(l);
		if (!fareLeg) {
			return undefined;
		}
		const { option, transfer, feed, index, position } = fareLeg;
		const profile = fares.profileOf(feed);
		const anyMedia = { ...profile, mediaNames: undefined };
		const own = legProducts(option, index);
		const first = legProducts(option, transfer.effectiveFareLegIndices[0]);
		const freeAnyway =
			own.some((p) => p.amount === 0 && applies(p, anyMedia)) ||
			!first.some((p) => p.amount > 0 && applies(p, anyMedia));
		const same =
			prev?.feedFaresIndex === l.feedFaresIndex && prev?.feedFareLegIndex === l.feedFareLegIndex;
		const covered = option.coveredFareLegs.includes(index) && !freeAnyway;
		const atChange = !same && position !== 0;
		const transferProducts = atChange ? transfer.transferProducts[position - 1] : [];
		const freeTransfer = atChange && transferProducts.length === 0 && covered;
		const included = same || (position === 0 && covered);
		const products = same || covered ? [] : own;
		const visible = (list: FareProduct[]) => filterProducts(list, profile).length > 0;
		return included || visible(products) || visible(transferProducts) || freeTransfer
			? {
					included,
					products,
					transferProducts,
					freeTransfer: freeTransfer ? first : undefined,
					profile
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
				profile={info.profile}
			/>
		{/if}
	</div>
{/if}
