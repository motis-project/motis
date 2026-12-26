<script lang="ts">
	import {
		ArrowRight,
		ArrowUp,
		ArrowDown,
		DollarSign,
		CircleX,
		TriangleAlert,
		Bike,
		Accessibility,
		ExternalLink
	} from '@lucide/svelte';
	import type {
		FareProduct,
		FareTransfer,
		Itinerary,
		Leg,
		Mode,
		Place,
		StepInstruction
	} from '@motis-project/motis-client';
	import Time from '$lib/Time.svelte';
	import DaySeparator from '$lib/DaySeparator.svelte';
	import ReservationRequired from '$lib/ReservationRequired.svelte';
	import { routeBorderColor, routeColor } from '$lib/modeStyle';
	import { formatDurationSec, formatDistanceMeters } from '$lib/formatDuration';
	import { Button } from '$lib/components/ui/button';
	import Route from '$lib/Route.svelte';
	import Alerts from '$lib/Alerts.svelte';
	import FareOptions from '$lib/FareOptions.svelte';
	import LegFares from '$lib/LegFares.svelte';
	import {
		combinedTransfers,
		fareBlocks,
		fareCategories,
		fareLegBlock,
		fareLines,
		formatList,
		formatSums,
		isPaidFareLeg,
		matchesCategory,
		mediaName,
		shownProducts,
		type FareOptionsBlock
	} from '$lib/fares';
	import { getModeName } from '$lib/getModeName';
	import { language, t } from '$lib/i18n/translation';
	import { isRealtime, onClickStop, onClickTrip } from '$lib/utils';
	import { normalizedContains } from '$lib/normalizedContains';
	import { formatDate, formatTime } from './toDateTime';
	import { getModeLabel } from './map/getModeLabel';
	import { pushState } from '$app/navigation';
	import { page } from '$app/state';
	const {
		itinerary: original
	}: {
		itinerary: Itinerary;
	} = $props();

	const fareBlockList = $derived(fareBlocks(original));
	let selectedFareLines = $state<number[]>([]);
	let fareCategoryList = $state<(string | undefined)[]>([]);
	$effect(() => {
		const blocks = fareBlocks(original);
		selectedFareLines = blocks.length === 0 ? [0] : blocks.map(() => 0);
		fareCategoryList =
			blocks.length === 0
				? [fareCategories(original).initial]
				: blocks.map((b) => b.initialCategory);
	});
	const fareOptionBlocks = $derived.by((): FareOptionsBlock[] => {
		if (fareBlockList.length === 0) {
			const { names, initial } = fareCategories(original);
			return [
				{
					title: undefined,
					lines: fareLines(original, fareCategoryList[0], initial),
					selected: selectedFareLines[0] ?? 0,
					category: fareCategoryList[0],
					categories: names
				}
			];
		}
		return fareBlockList.map((b, i) => ({
			title: formatList(b.agencies),
			lines: fareLines(original, fareCategoryList[i], b.initialCategory, b.indices[0]),
			selected: selectedFareLines[i] ?? 0,
			category: fareCategoryList[i],
			categories: b.categories
		}));
	});
	const selectedLines = $derived(fareOptionBlocks.map((b) => b.lines[b.selected]));
	const fareLegBlocks = $derived(fareLegBlock(original, fareBlockList));
	const fareTotal = $derived.by(() => {
		const picks = selectedLines.filter((_, i) => fareOptionBlocks[i].lines.length > 0);
		if (fareBlockList.length === 0 || picks.length === 0) {
			return undefined;
		}
		if (picks.some((l) => l?.amount === undefined)) {
			return undefined;
		}
		return formatSums(picks.map((l) => ({ amount: l!.amount, currency: l!.currency })));
	});

	const fareLegPositions = (transfers: FareTransfer[]) =>
		transfers.flatMap((t, i) => t.effectiveFareLegProducts.map((_, j) => [i, j]));

	const selectedTransfers = $derived.by((): FareTransfer[] | undefined => {
		if (fareBlockList.length !== 0) {
			return combinedTransfers(original, fareBlockList, selectedLines);
		}
		const option = selectedLines[0]?.option ?? 0;
		return option === 0 ? undefined : original.fareOptions?.[option]?.fareTransfers;
	});

	const itinerary = $derived.by((): Itinerary => {
		const transfers = selectedTransfers;
		if (!transfers || !original.fareTransfers) {
			return original;
		}
		const from = fareLegPositions(original.fareTransfers);
		const to = fareLegPositions(transfers);
		return {
			...original,
			fareTransfers: transfers,
			legs: original.legs.map((l) => {
				const p = from.findIndex(
					([i, j]) => i === l.fareTransferIndex && j === l.effectiveFareLegIndex
				);
				return p === -1
					? l
					: { ...l, fareTransferIndex: to[p][0], effectiveFareLegIndex: to[p][1] };
			})
		};
	});

	const legBlock = (l: Leg): number => {
		if (fareBlockList.length === 0) {
			return 0;
		}
		const transfers = itinerary.fareTransfers ?? [];
		let pos = l.effectiveFareLegIndex ?? 0;
		for (let i = 0; i < (l.fareTransferIndex ?? 0); ++i) {
			pos += transfers[i].effectiveFareLegProducts.length;
		}
		return fareLegBlocks[pos] ?? -1;
	};
	const legCategory = (l: Leg) => fareCategoryList[legBlock(l)];
	const legMedia = (l: Leg) => {
		const names = (selectedLines[legBlock(l)]?.media ?? []).map(mediaName);
		return names.length === 0 ? undefined : names;
	};

	const isTransitLeg = (l: Leg) => !!l.displayName;
	const isRelevantLeg = (l: Leg) => l.duration !== 0 || isTransitLeg(l);

	let legs = $derived<Leg[]>(itinerary.legs);

	const lastLeg = $derived(legs.findLast(isRelevantLeg));

	const dayOffset = (t: string, ref: string, tz: string | undefined): number => {
		const fmt = new Intl.DateTimeFormat('en-CA', {
			timeZone: tz,
			year: 'numeric',
			month: '2-digit',
			day: '2-digit'
		});
		const tDay = Date.parse(fmt.format(new Date(t)));
		const refDay = Date.parse(fmt.format(new Date(ref)));
		return Math.round((tDay - refDay) / 86400000);
	};

	const shortWeekday = (t: string, tz: string | undefined): string =>
		new Intl.DateTimeFormat(language, { weekday: 'long', timeZone: tz }).format(new Date(t));

	const applyAlternative = (target: Leg, alt: Leg[]) => {
		const idx = legs.indexOf(target);
		if (idx < 0) {
			return;
		}
		const altTransitIdx = alt.findIndex(isTransitLeg);
		if (altTransitIdx < 0) {
			return;
		}

		// At journey boundaries (no prev/next transit), replace all non-transit
		// legs on that side so sharing/on-demand chains like WALK-RENTAL-WALK
		// get fully swapped. Elsewhere, replace at most the single walk transfer.
		const hasPrevTransit = legs.slice(0, idx).some(isTransitLeg);
		const hasNextTransit = legs.slice(idx + 1).some(isTransitLeg);
		const ingressStart = hasPrevTransit ? idx - 1 : 0;
		const egressEnd = hasNextTransit ? idx + 2 : legs.length;

		const currentIngress = legs.slice(ingressStart, idx);
		const currentEgress = legs.slice(idx + 1, egressEnd);
		const altIngress = alt.slice(0, altTransitIdx);
		const altEgress = alt.slice(altTransitIdx + 1);

		// Make currently displayed connection an alternative
		// so the user can switch back.
		const oldEntry: Leg[] = [
			...currentIngress,
			{ ...target, alternatives: undefined },
			...currentEgress
		];

		// Drop picked alternative.
		const transitStart = (entry: Leg[]) => entry.find(isTransitLeg)?.startTime ?? '';
		const remainingAlts = (target.alternatives ?? []).filter((a) => a !== alt);
		const newAlternatives = [...remainingAlts, oldEntry].sort((a, b) =>
			!hasPrevTransit && hasNextTransit
				? transitStart(b).localeCompare(transitStart(a))
				: transitStart(a).localeCompare(transitStart(b))
		);

		const newTransit: Leg = {
			...alt[altTransitIdx],
			alternatives: newAlternatives
		};
		const newLegs: Leg[] = [...altIngress, newTransit, ...altEgress];
		const updated = [...original.legs];
		updated.splice(ingressStart, egressEnd - ingressStart, ...newLegs);
		pushState('', {
			...page.state,
			selectedItinerary: { ...original, legs: updated }
		});
	};
</script>

{#snippet stopTimes(
	timestamp: string,
	scheduledTimestamp: string,
	isRealtime: boolean,
	p: Place,
	mode: Mode,
	isStartOrEnd: number,
	prevScheduledTimestamp: string | undefined,
	hidePlatform?: boolean
)}
	{@const arriveBy = isStartOrEnd == 0 || isStartOrEnd == 1}
	<DaySeparator
		class="mb-2"
		previous={prevScheduledTimestamp}
		timestamp={scheduledTimestamp}
		timeZone={p.tz}
	/>
	{@const textColor = isStartOrEnd == 0 ? '' : 'font-semibold'}
	<div class="flex items-baseline justify-between w-full {textColor}">
		<div class="flex justify-between">
			<Time
				variant="schedule"
				class="w-14 md:w-16"
				timeZone={p.tz}
				{isRealtime}
				{timestamp}
				{scheduledTimestamp}
				{arriveBy}
			/>
			<Time
				variant="realtime"
				class="w-14 md:w-16"
				timeZone={p.tz}
				{isRealtime}
				{timestamp}
				{scheduledTimestamp}
				{arriveBy}
			/>
		</div>
		<div class="w-full">
			{#if p.stopId}
				{@const pickupNotAllowedOrEnd = p.pickupType == 'NOT_ALLOWED' && isStartOrEnd != 1}
				{@const dropoffNotAllowedOrStart = p.dropoffType == 'NOT_ALLOWED' && isStartOrEnd != -1}
				<div class="flex items-center justify-between">
					<div class="flex flex-row items-center justify-center">
						<Button
							class="text-[length:inherit] leading-none justify-normal text-wrap p-0 text-left {textColor}"
							variant="link"
							onclick={() => onClickStop(p.name, p.stopId!, new Date(timestamp))}
						>
							{p.name}
						</Button>

						<Alerts alerts={p.alerts} tz={p.tz} variant="icon" />
					</div>
					{#if p.track && !hidePlatform}
						{@const fullName =
							(getModeLabel(mode) == 'Track' ? t.track : t.platform) + ' ' + p.track}
						<span
							class="text-nowrap px-2 border rounded-xl ml-1 mr-4"
							title={fullName}
							aria-label={fullName}
						>
							{getModeLabel(mode) == 'Track' ? t.trackAbr : t.platformAbr}
							{p.track}
						</span>
					{/if}
				</div>
				<div>
					{#if (p as Place & { switchTo?: Leg }).switchTo}
						{@const switchTo = (p as Place & { switchTo: Leg }).switchTo}
						<div class="flex items-center text-sm mt-1">
							{t.continuesAs}
							{switchTo.displayName!}
							<ArrowRight class="mx-1 size-4" />
							{switchTo.headsign}
						</div>
					{/if}
					{#if pickupNotAllowedOrEnd || dropoffNotAllowedOrStart}
						<div class="flex items-center text-destructive text-sm mt-1">
							<CircleX class="stroke-destructive size-4" />
							<span class="ml-1 leading-none">
								{pickupNotAllowedOrEnd && dropoffNotAllowedOrStart
									? t.inOutDisallowed
									: pickupNotAllowedOrEnd
										? t.inDisallowed
										: t.outDisallowed}
							</span>
						</div>
					{/if}
				</div>
			{:else}
				<span>{p.name || p.flex}</span>
			{/if}
		</div>
	</div>
{/snippet}

{#snippet streetLeg(l: Leg)}
	{@const stepsWithElevation = l.steps?.filter(
		(s: StepInstruction) => s.elevationUp || s.elevationDown
	)}
	{@const stepsWithToll = l.steps?.filter((s: StepInstruction) => s.toll)}
	{@const stepsWithAccessRestriction = l.steps?.filter((s: StepInstruction) => s.accessRestriction)}

	<div class="py-12 flex flex-col gap-y-4 text-muted-foreground">
		<span class="ml-6">
			{formatDurationSec(l.duration)}
			{getModeName(l)}
			{formatDistanceMeters(l.distance)}
		</span>
		{#if l.rental && l.rental.systemName}
			<span class="ml-6">
				{t.sharingProvider}:
				<a href={l.rental.url} target="_blank" class="hover:underline">{l.rental.systemName}</a>
			</span>
		{/if}
		{#if l.rental?.returnConstraint == 'ROUNDTRIP_STATION'}
			<span class="ml-6">
				{t.roundtripStationReturnConstraint}
			</span>
		{/if}
		{#if l.rental?.rentalUriWeb}
			<span class="ml-6">
				<Button class="font-bold" variant="outline" href={l.rental.rentalUriWeb} target="_blank">
					{t.rent}
				</Button>
			</span>
		{/if}
		{#if stepsWithElevation && stepsWithElevation.length > 0}
			<div class="ml-6 flex items-center gap-2 text-xs">
				{t.incline}
				<div class="flex items-center">
					<ArrowUp class="size-4" />
					{stepsWithElevation.reduce((acc: number, s: StepInstruction) => acc + s.elevationUp!, 0)} m
				</div>
				<div class="flex items-center">
					<ArrowDown class="size-4" />
					{stepsWithElevation.reduce(
						(acc: number, s: StepInstruction) => acc + s.elevationDown!,
						0
					)} m
				</div>
			</div>
		{/if}
		{#if stepsWithToll && stepsWithToll.length > 0}
			<div class="ml-6 flex items-center gap-2 text-sm text-orange-500">
				<DollarSign class="size-4" />
				{t.toll}
			</div>
		{/if}
		{#if stepsWithAccessRestriction && stepsWithAccessRestriction.length > 0}
			<div class="ml-6 flex items-center gap-2 text-sm text-orange-500">
				<CircleX class="size-4" />
				{t.accessRestriction}
				({stepsWithAccessRestriction
					.map((s) => s.accessRestriction)
					.filter((value, index, array) => array.indexOf(value) === index)
					.join(', ')})
			</div>
		{/if}
	</div>
{/snippet}

{#snippet ticketInfo(prevTransitLeg: Leg | undefined, l: Leg)}
	{#if itinerary.fareTransfers != undefined && l.fareTransferIndex != undefined && l.effectiveFareLegIndex != undefined}
		{@const fareTransfer = itinerary.fareTransfers[l.fareTransferIndex]}
		{@const sameFareLeg =
			prevTransitLeg !== undefined &&
			prevTransitLeg.fareTransferIndex === l.fareTransferIndex &&
			prevTransitLeg.effectiveFareLegIndex === l.effectiveFareLegIndex}
		{@const first = l.effectiveFareLegIndex === 0}
		{@const fareCategory = legCategory(l)}
		{@const fareMedia = legMedia(l)}
		{@const own = fareTransfer.effectiveFareLegProducts[l.effectiveFareLegIndex].flat()}
		{@const freeAnyway =
			own.some((p) => p.amount === 0 && matchesCategory(p, fareCategory)) ||
			!fareTransfer.effectiveFareLegProducts[0]
				.flat()
				.some((p) => p.amount > 0 && matchesCategory(p, fareCategory))}
		{@const atChange = !sameFareLeg && !first}
		{@const transferProducts = atChange
			? (fareTransfer.transferProducts?.[l.effectiveFareLegIndex - 1] ?? [])
			: []}
		{@const coveredByTransfer =
			fareTransfer.rules !== undefined && !isPaidFareLeg(fareTransfer, l.effectiveFareLegIndex)}
		{@const freeTransfer =
			atChange && transferProducts.length === 0 && coveredByTransfer && !freeAnyway}
		{@const included = sameFareLeg || (fareTransfer.rules?.[0] === 'AB' && first && !freeAnyway)}
		{@const products = included || (coveredByTransfer && !freeAnyway) ? [] : own}
		{@const visible = (list: FareProduct[]) =>
			shownProducts(list, fareCategory, fareMedia).length > 0}
		{#if included || visible(products) || visible(transferProducts) || freeTransfer}
			<div class="pr-6 my-8 flex flex-col gap-2">
				{#if included}
					<span class="text-xs font-bold">{t.includedInTicket}</span>
				{:else}
					<LegFares
						{products}
						{transferProducts}
						freeTransferProducts={freeTransfer
							? fareTransfer.effectiveFareLegProducts[0].flat()
							: undefined}
						category={fareCategory}
						allowedMedia={fareMedia}
					/>
				{/if}
			</div>
		{/if}
	{/if}
{/snippet}

<div class="text-lg max-w-full">
	{#each legs as l, i (i)}
		{@const isLast = i == legs.length - 1}
		{@const isLastPred = i == legs.length - 2}
		{@const pred = i == 0 ? undefined : legs[i - 1]}
		{@const next = isLast ? undefined : legs[i + 1]}
		{@const prevTransitLeg = legs.slice(0, i).find((l) => l.tripId)}
		{#if isTransitLeg(l)}
			<div class="w-full flex justify-between items-center space-x-1">
				<Route {onClickTrip} {l} />
				{#if pred && (pred.from.track || isRelevantLeg(pred)) && (i != 1 || isTransitLeg(pred))}
					<div class="border-t h-0 grow shrink"></div>
					<div class="text-sm text-muted-foreground leading-none px-2 text-center">
						{#if pred.duration}
							{formatDurationSec(pred.duration)} {t.walk}
						{/if}
						{#if pred.distance}
							({Math.round(pred.distance)} m)
						{/if}
					</div>
				{/if}
				<div class="border-t h-0 grow shrink"></div>
			</div>

			<div class="pt-4 pb-2 pl-4 sm:pl-6 border-l-4 left-4 relative" style={routeBorderColor(l)}>
				{@render stopTimes(
					l.startTime,
					l.scheduledStartTime,
					isRealtime(l.from.departureTimestampReason, l.realTime),
					l.from,
					l.mode,
					-1,
					pred?.scheduledEndTime
				)}
				<div class="flex items-center">
					<ArrowRight class="stroke-muted-foreground size-4" />
					<span class="ml-1">
						{#if l.tripTo}
							<Button
								class="text-[length:inherit] text-muted-foreground leading-none justify-normal text-wrap text-left "
								variant="link"
								onclick={() =>
									onClickStop(
										l.tripTo!.name,
										l.tripTo!.stopId!,
										new Date(l.tripTo!.arrival!),
										true
									)}
							>
								{l.headsign}
								{#if !l.headsign || !normalizedContains(l.headsign, l.tripTo.name)}
									<br />({l.tripTo.name})
								{/if}
							</Button>
						{:else}
							{l.headsign}
						{/if}
					</span>
				</div>

				<Alerts alerts={l.alerts} tz={l.from.tz || l.to.tz} variant="full" />

				{#if l.alternatives && l.alternatives.length > 0}
					{@const hasPrevTransit = legs.slice(0, i).some(isTransitLeg)}
					{@const hasNextTransit = legs.slice(i + 1).some(isTransitLeg)}
					<div class="mt-3 mb-1 pl-2 text-xs text-muted-foreground">
						{!hasPrevTransit && hasNextTransit ? t.earlierAlternatives : t.laterAlternatives}
					</div>
					<div class="mb-3 flex gap-2 overflow-hidden">
						{#each l.alternatives.slice(0, 3) as alt, ai (ai)}
							{@const transit = alt.find(isTransitLeg)!}
							{@const startOffset = dayOffset(transit.startTime, l.startTime, transit.from.tz)}
							{@const fromDiffers = transit.from.name !== l.from.name}
							{@const toDiffers = transit.to.name !== l.to.name}
							<button
								type="button"
								class="flex-none flex flex-col gap-1 rounded-lg border border-border bg-muted hover:brightness-95 dark:hover:brightness-125 transition p-2 min-w-fit text-left cursor-pointer"
								onclick={() => applyAlternative(l, alt)}
							>
								<div class="text-xs text-muted-foreground tabular-nums text-center">
									{#if startOffset !== 0}
										{shortWeekday(transit.startTime, transit.from.tz)}
									{/if}
									{formatTime(new Date(transit.startTime), transit.from.tz)}
									–
									{formatTime(new Date(transit.endTime!), transit.to.tz)}
								</div>
								{#if fromDiffers || toDiffers}
									<div
										class="flex items-center justify-center gap-1 text-xs text-orange-500"
										title="{t.differentStops}: {transit.from.name} → {transit.to.name}"
									>
										<TriangleAlert class="size-4" />
										<span>{t.differentStops}</span>
									</div>
								{/if}
								<Route {onClickTrip} l={transit} compact class="pointer-events-none" />
							</button>
						{/each}
					</div>
				{/if}

				<div class="m-4">
					{#if l.reservation == 'COMPULSORY'}
						<div title={t.compulsoryReservation} class="inline">
							<ReservationRequired aria-label={t.compulsoryReservation} class="inline" />
						</div>
					{/if}

					{#if l.bikesAllowed}
						<div title={t.bikesAllowed} class="inline">
							<Bike aria-label={t.bikesAllowed} class="inline" />
						</div>
					{/if}

					{#if l.wheelchairAccessible == 'ACCESSIBLE'}
						<div title={t.wheelchairAccessible} class="inline">
							<Accessibility aria-label={t.wheelchairAccessible} class="inline" />
						</div>
					{/if}
				</div>

				{#if l.routeUrl || (l.ticketUrls && l.ticketUrls.web) || (l.agencyUrl && l.agencyName)}
					<div class="mt-2 mr-4">
						{#if l.routeUrl}
							<Button
								variant="secondary"
								href={l.routeUrl}
								target="_blank"
								class="overflow-hidden text-ellipsis whitespace-nowrap px-4 inline-block"
							>
								<ExternalLink class="inline" />
								{t.routeInformation}
							</Button>
						{/if}
						{#if (l.ticketUrls && l.ticketUrls.web) || l.agencyFareUrl}
							<Button
								variant="secondary"
								href={(l.ticketUrls && l.ticketUrls.web) || l.agencyFareUrl}
								target="_blank"
								class="overflow-hidden text-ellipsis whitespace-nowrap px-4 inline-block"
							>
								<ExternalLink class="inline" />
								{t.tickets}
							</Button>
						{/if}
						{#if l.agencyUrl && l.agencyName}
							<Button
								variant="secondary"
								href={l.agencyUrl}
								target="_blank"
								class="overflow-hidden text-ellipsis whitespace-nowrap px-4 inline-block"
							>
								<ExternalLink class="inline" />
								{l.agencyName}
							</Button>
						{/if}
					</div>
				{/if}

				{#if l.loopedCalendarSince}
					<div class="mt-2 flex items-center text-destructive leading-none">
						{t.dataExpiredSince}
						{formatDate(new Date(l.loopedCalendarSince), l.from.tz)}
					</div>
				{/if}
				{#if l.cancelled}
					<div class="mt-2 flex items-center text-destructive leading-none">
						<CircleX class="stroke-destructive size-4" />
						<span class="ml-1 font-bold">{t.tripCancelled}</span>
					</div>
				{/if}
				{#if !l.scheduled}
					<div class="mt-2 flex items-center text-green-600 leading-none">
						<span class="ml-1">{t.unscheduledTrip}</span>
					</div>
				{/if}
				{@render ticketInfo(prevTransitLeg, l)}
				{#if l.intermediateStops?.length === 0}
					<div class="py-10 pl-4 md:pl-4 flex items-center text-muted-foreground">
						{t.tripIntermediateStops(0)} ({formatDurationSec(l.duration)})
					</div>
				{:else}
					<details class="[&_.collapsible]:open:-rotate-180 my-2">
						<summary class="py-10 pl-4 md:pl-4 flex items-center text-muted-foreground">
							<svg
								class="collapsible rotate-0 transform transition-all duration-300"
								fill="none"
								height="20"
								width="20"
								stroke="currentColor"
								stroke-linecap="round"
								stroke-linejoin="round"
								stroke-width="2"
								viewBox="0 0 24 24"
							>
								<polyline points="6 9 12 15 18 9"></polyline>
							</svg>
							<span class="ml-2 cursor-pointer">
								{t.tripIntermediateStops(l.intermediateStops?.length ?? 0)}
								({formatDurationSec(l.duration)})
							</span>
						</summary>
						<div class="grid gap-2 items-start content-start pb-2">
							{#each l.intermediateStops! as s, i (i)}
								{@render stopTimes(
									s.arrival!,
									s.scheduledArrival!,
									isRealtime(s.arrivalTimestampReason, l.realTime),
									s,
									l.mode,
									0,
									undefined
								)}
							{/each}
						</div>
					</details>
				{/if}

				{#if !isLast && !(isLastPred && !isRelevantLeg(next!))}
					{@render stopTimes(
						l.endTime!,
						l.scheduledEndTime!,
						isRealtime(l.to.arrivalTimestampReason, l.realTime),
						l.to,
						l.mode,
						1,
						l.scheduledStartTime
					)}
				{/if}

				{#if isLast || (isLastPred && !isRelevantLeg(next!))}
					<!-- fill visual gap -->
					<div class="pb-2"></div>
				{/if}
			</div>
		{:else if !(isLast && !isRelevantLeg(l)) && ((i == 0 && isRelevantLeg(l)) || !next || !isTransitLeg(next) || l.mode != 'WALK' || (pred && (pred.mode == 'BIKE' || (l.mode == 'WALK' && pred.mode == 'CAR') || pred.mode == 'RENTAL')))}
			<Route {onClickTrip} {l} />
			<div class="pt-2 pb-2 pl-4 sm:pl-6 border-l-4 left-4 relative" style={routeBorderColor(l)}>
				{@render stopTimes(
					l.startTime,
					l.scheduledStartTime,
					l.realTime,
					l.from,
					l.mode,
					-1,
					pred?.scheduledEndTime,
					true
				)}
				{#if l.mode == 'FLEX'}
					<div class="mt-2 flex items-center leading-none">
						<span class="ml-1 text-sm">
							{formatTime(new Date(l.from.flexStartPickupDropOffWindow!), l.from.tz)} -
							{formatTime(new Date(l.from.flexEndPickupDropOffWindow!), l.from.tz)}
						</span>
					</div>
				{/if}
				{@render streetLeg(l)}
				{#if !isLast}
					{@render stopTimes(
						l.endTime,
						l.scheduledEndTime,
						l.realTime,
						l.to,
						l.mode,
						1,
						l.scheduledStartTime,
						true
					)}
				{/if}
			</div>
		{/if}
	{/each}
	<div class="relative pl-4 md:pl-6 left-5">
		<div
			class="absolute left-[-9px] w-[15px] h-[15px] rounded-full"
			style={routeColor(lastLeg!)}
		></div>
		<div class="relative top-[-6px] mb-[-6px]">
			{@render stopTimes(
				lastLeg!.endTime,
				lastLeg!.scheduledEndTime,
				isRealtime(lastLeg!.to.arrivalTimestampReason, lastLeg!.realTime),
				lastLeg!.to,
				lastLeg!.mode,
				1,
				lastLeg!.scheduledStartTime
			)}
		</div>
	</div>
	{#if itinerary.fareOptions}
		<FareOptions
			blocks={fareOptionBlocks}
			total={fareTotal}
			onCategory={(b, c) => {
				fareCategoryList[b] = c;
				selectedFareLines[b] = 0;
			}}
			onSelect={(b, i) => (selectedFareLines[b] = i)}
		/>
	{/if}
</div>
