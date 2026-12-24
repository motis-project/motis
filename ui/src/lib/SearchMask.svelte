<script lang="ts">
	import { t } from '$lib/i18n/translation';
	import { ArrowRight, ArrowUpDown, LocateFixed } from '@lucide/svelte';
	import type * as maplibregl from 'maplibre-gl';
	import Button from '$lib/components/ui/button/button.svelte';
	import {
		type CyclingSpeed,
		type PedestrianSpeed,
		type ElevationCosts,
		type Mode,
		type PedestrianProfile,
		type ServerConfig
	} from '@motis-project/motis-client';
	import AddressTypeahead from '$lib/AddressTypeahead.svelte';
	import AdvancedOptions from '$lib/AdvancedOptions.svelte';
	import { posToLocation, type Location } from '$lib/Location';
	import type { PrePostDirectMode } from '$lib/Modes';
	import TimeSelect from '$lib/TimeSelect.svelte';

	let {
		geocodingBiasPlace,
		serverConfig,
		advancedOptionsOpen = $bindable(),
		from = $bindable(),
		to = $bindable(),
		time = $bindable(),
		timeIsNow = $bindable(),
		arriveBy = $bindable(),
		pedestrianProfile = $bindable(),
		useRoutedTransfers = $bindable(),
		maxTransfers = $bindable(),
		requireCarTransport = $bindable(),
		requireBikeTransport = $bindable(),
		noCompulsoryReservation = $bindable(),
		transitModes = $bindable(),
		preTransitModes = $bindable(),
		postTransitModes = $bindable(),
		directModes = $bindable(),
		elevationCosts = $bindable(),
		transferTimeFactor = $bindable(),
		maxPreTransitTime = $bindable(),
		maxPostTransitTime = $bindable(),
		maxDirectTime = $bindable(),
		ignorePreTransitRentalReturnConstraints = $bindable(),
		ignorePostTransitRentalReturnConstraints = $bindable(),
		ignoreDirectRentalReturnConstraints = $bindable(),
		preTransitProviderGroups = $bindable(),
		postTransitProviderGroups = $bindable(),
		directProviderGroups = $bindable(),
		vehicleHeight = $bindable(),
		vehicleWidth = $bindable(),
		vehicleLength = $bindable(),
		vehicleWeight = $bindable(),
		vehicleHazmat = $bindable(),
		vehicleHazmatWater = $bindable(),
		vehicleAxleCount = $bindable(),
		vehicleAxleLoad = $bindable(),
		vehicleTrailer = $bindable(),
		vehicleTopSpeed = $bindable(),
		vehicleLezAccess = $bindable(),
		via = $bindable(),
		viaMinimumStay = $bindable(),
		viaLabels = $bindable(),
		pedestrianSpeed = $bindable(),
		cyclingSpeed = $bindable(),
		additionalTransferTime = $bindable(),
		minimizeNonTransit = $bindable(),
		minimizeModeSwitches = $bindable(),
		avoidModes = $bindable(),
		hasDebug = false,
		onSearch
	}: {
		geocodingBiasPlace?: maplibregl.LngLatLike;
		serverConfig: ServerConfig | undefined;
		advancedOptionsOpen: boolean;
		from: Location;
		to: Location;
		time: Date;
		timeIsNow: boolean;
		arriveBy: boolean;
		pedestrianProfile: PedestrianProfile;
		useRoutedTransfers: boolean;
		maxTransfers: number;
		requireCarTransport: boolean;
		requireBikeTransport: boolean;
		noCompulsoryReservation: boolean;
		transitModes: Mode[];
		preTransitModes: PrePostDirectMode[];
		postTransitModes: PrePostDirectMode[];
		directModes: PrePostDirectMode[];
		elevationCosts: ElevationCosts;
		transferTimeFactor: number;
		maxPreTransitTime: number;
		maxPostTransitTime: number;
		maxDirectTime: number;
		ignorePreTransitRentalReturnConstraints: boolean;
		ignorePostTransitRentalReturnConstraints: boolean;
		ignoreDirectRentalReturnConstraints: boolean;
		preTransitProviderGroups: string[];
		postTransitProviderGroups: string[];
		directProviderGroups: string[];
		vehicleHeight: number;
		vehicleWidth: number;
		vehicleLength: number;
		vehicleWeight: number;
		vehicleHazmat: boolean;
		vehicleHazmatWater: boolean;
		vehicleAxleCount: number;
		vehicleAxleLoad: number;
		vehicleTrailer: boolean;
		vehicleTopSpeed: number;
		vehicleLezAccess: boolean;
		via: undefined | Location[];
		viaMinimumStay: undefined | number[];
		viaLabels: Record<string, string>;
		pedestrianSpeed: PedestrianSpeed | undefined;
		cyclingSpeed: CyclingSpeed;
		additionalTransferTime: number | undefined;
		minimizeNonTransit: boolean;
		minimizeModeSwitches: boolean;
		avoidModes: Mode[];
		hasDebug: boolean;
		onSearch: () => void;
	} = $props();

	let fromItems = $state<Array<Location>>([]);
	let toItems = $state<Array<Location>>([]);
	const getLocation = () => {
		if (navigator && navigator.geolocation) {
			navigator.geolocation.getCurrentPosition(applyPosition, (e) => console.log(e), {
				enableHighAccuracy: true
			});
		}
	};

	const applyPosition = (position: { coords: { latitude: number; longitude: number } }) => {
		from = posToLocation({ lat: position.coords.latitude, lon: position.coords.longitude }, 0);
	};
</script>

<div
	id="searchmask-container"
	class="flex max-h-full min-h-0 flex-col space-y-4 overflow-hidden p-4 relative"
>
	<AddressTypeahead
		place={geocodingBiasPlace}
		name="from"
		placeholder={t.from}
		class="pr-8"
		bind:selected={from}
		bind:items={fromItems}
	/>
	<AddressTypeahead
		place={geocodingBiasPlace}
		name="to"
		placeholder={t.to}
		bind:selected={to}
		bind:items={toItems}
	/>
	<Button
		variant="ghost"
		title={t.myLocation}
		class="absolute z-10 right-4 top-0"
		size="icon"
		onclick={() => getLocation()}
	>
		<LocateFixed class="w-5 h-5" />
	</Button>
	<Button
		class="absolute z-10 right-14 top-6"
		variant="outline"
		title={t.reverseDirections}
		size="icon"
		onclick={() => {
			const tmp = to;
			to = from;
			from = tmp;

			const tmpItems = toItems;
			toItems = fromItems;
			fromItems = tmpItems;
		}}
	>
		<ArrowUpDown class="w-5 h-5" />
	</Button>
	<div class="flex min-h-0 flex-row flex-wrap items-center gap-2">
		<TimeSelect bind:time bind:arriveBy bind:now={timeIsNow} />
		<div class="ml-auto flex shrink-0 items-center gap-2">
			<AdvancedOptions
				{serverConfig}
				bind:advancedOptionsOpen
				bind:useRoutedTransfers
				bind:wheelchair={
					() => pedestrianProfile === 'WHEELCHAIR',
					(v) => (pedestrianProfile = v ? 'WHEELCHAIR' : 'FOOT')
				}
				bind:maxTransfers
				maxTravelTime={undefined}
				bind:requireBikeTransport
				bind:requireCarTransport
				bind:noCompulsoryReservation
				bind:transitModes
				bind:preTransitModes
				bind:postTransitModes
				bind:directModes
				bind:transferTimeFactor
				bind:maxPreTransitTime
				bind:maxPostTransitTime
				bind:maxDirectTime
				bind:elevationCosts
				bind:ignorePreTransitRentalReturnConstraints
				bind:ignorePostTransitRentalReturnConstraints
				bind:ignoreDirectRentalReturnConstraints
				bind:preTransitProviderGroups
				bind:postTransitProviderGroups
				bind:directProviderGroups
				bind:vehicleHeight
				bind:vehicleWidth
				bind:vehicleLength
				bind:vehicleWeight
				bind:vehicleHazmat
				bind:vehicleHazmatWater
				bind:vehicleAxleCount
				bind:vehicleAxleLoad
				bind:vehicleTrailer
				bind:vehicleTopSpeed
				bind:vehicleLezAccess
				bind:via
				bind:viaMinimumStay
				bind:viaLabels
				bind:pedestrianSpeed
				bind:cyclingSpeed
				bind:additionalTransferTime
				bind:pedestrianProfile
				bind:minimizeNonTransit
				bind:minimizeModeSwitches
				bind:avoidModes
				{hasDebug}
			/>
			<Button
				class="h-11 w-11 bg-blue-600 text-white hover:bg-blue-700 sm:h-10 sm:w-12"
				size="icon"
				title={t.search}
				aria-label={t.search}
				onclick={onSearch}
			>
				<ArrowRight class="h-5 w-5" />
			</Button>
		</div>
	</div>
</div>
