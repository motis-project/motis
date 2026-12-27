<script lang="ts">
	import {
		X,
		Palette,
		Rss,
		Ban,
		LocateFixed,
		MapPin,
		TrainFront,
		Waypoints,
		MountainSnow,
		Compass,
		RefreshCw
	} from '@lucide/svelte';
	import { MediaQuery } from 'svelte/reactivity';
	import { getStyle } from '$lib/map/style';
	import Map from '$lib/map/Map.svelte';
	import Control from '$lib/map/Control.svelte';
	import SearchMask from '$lib/SearchMask.svelte';
	import { parseLocation, posToLocation, type Location } from '$lib/Location';
	import { Card } from '$lib/components/ui/card';
	import {
		initial,
		oneToAll,
		plan,
		type ElevationCosts,
		type PlanResponse,
		type Itinerary,
		type Mode,
		type PedestrianProfile,
		type Place,
		type PlanData,
		type ReachablePlace,
		type RentalFormFactor,
		type ServerConfig,
		type CyclingSpeed,
		type PedestrianSpeed,
		refreshItinerary,
		type Match
	} from '@motis-project/motis-client';
	import ItineraryList from '$lib/ItineraryList.svelte';
	import ConnectionDetail from '$lib/ConnectionDetail.svelte';
	import { Button } from '$lib/components/ui/button';
	import ItineraryGeoJson from '$lib/map/itineraries/ItineraryGeoJSON.svelte';
	import * as maplibregl from 'maplibre-gl';
	import { browser } from '$app/environment';
	import { getUrlArray, onClickStop, onClickTrip, pushStateWithQueryString } from '$lib/utils';
	import Debug from '$lib/Debug.svelte';
	import Marker from '$lib/map/Marker.svelte';
	import Popup from '$lib/map/Popup.svelte';
	import LevelSelect from '$lib/LevelSelect.svelte';
	import { lngLatToStr } from '$lib/lngLatToStr';
	import Drawer from '$lib/map/Drawer.svelte';
	import { client, oneToAllDefaults } from '@motis-project/motis-client';
	import StopTimes from '$lib/StopTimes.svelte';
	import { onMount, tick, untrack } from 'svelte';
	import { initialRequestError, language, t } from '$lib/i18n/translation';
	import { pushState, replaceState } from '$app/navigation';
	import { page } from '$app/state';
	import { preprocessItinerary, updateItinerary } from '$lib/preprocessItinerary';
	import * as Tabs from '$lib/components/ui/tabs';
	import * as Select from '$lib/components/ui/select';
	import DeparturesMask from '$lib/DeparturesMask.svelte';
	import Isochrones from '$lib/map/Isochrones.svelte';
	import IsochronesInfo from '$lib/IsochronesInfo.svelte';
	import type { IsochronesOptions, IsochronesPos } from '$lib/map/IsochronesShared';
	import IsochronesMask from '$lib/IsochronesMask.svelte';
	import Rentals from '$lib/map/rentals/Rentals.svelte';
	import Routes from '$lib/map/routes/Routes.svelte';
	import {
		getFormFactors,
		getPrePostDirectModes,
		possibleTransitModes,
		prePostModesToModes,
		type PrePostDirectMode
	} from '$lib/Modes';
	import { defaultQuery } from '$lib/defaults';
	import { LEVEL_MIN_ZOOM } from '$lib/constants';
	import StopGeoJSON from '$lib/map/stops/StopsGeoJSON.svelte';
	import RailViz from '$lib/RailViz.svelte';
	import StopsView from '$lib/map/stops/StopsView.svelte';
	import { formatDate } from '$lib/toDateTime';
	import { getPageTitle } from '$lib/pageTitle';

	const urlParams = browser ? new URLSearchParams(window.location.search) : undefined;

	const hasDebug: boolean = Boolean(urlParams?.has('debug'));
	const hasDark: boolean = Boolean(urlParams?.has('dark'));
	const hasLight: boolean = Boolean(urlParams?.has('light'));
	const isSmallScreen = new MediaQuery('(max-width: 768px)');
	let activeTab = $derived<'connections' | 'departures' | 'isochrones'>(
		page.state.activeTab ??
			(urlParams?.has('one')
				? 'isochrones'
				: urlParams?.has('stopId')
					? 'departures'
					: 'connections')
	);
	const setActiveTab = (tab: typeof activeTab) => {
		activeTab = tab;
		pushState('', { activeTab: tab });
	};
	let dataAttributionLink: string | undefined = $state(undefined);
	type ColorMode = 'none' | 'stops' | 'rt' | 'route' | 'mode';
	let colorMode = $state<ColorMode>('stops');
	const colorModeOptions: { value: ColorMode; label: string; icon: typeof Ban }[] = [
		{ value: 'none', label: t.colorMode.none, icon: Ban },
		{ value: 'stops', label: t.colorMode.stops, icon: MapPin },
		{ value: 'route', label: t.colorMode.route, icon: Palette },
		{ value: 'mode', label: t.colorMode.mode, icon: TrainFront },
		{ value: 'rt', label: t.colorMode.rt, icon: Rss }
	];
	let showMap = $state(!isSmallScreen.current);
	let showRoutes = $state(false);
	let lastOneToAllQuery: Parameters<typeof oneToAll>[0] | undefined = undefined;
	let lastPlanQuery: PlanData | undefined = undefined;
	let serverConfig: ServerConfig | undefined = $state();
	let dataLoaded: boolean = $state(false);
	let initialError = $state<{ message: string; status: number | undefined }>();
	let initialLoading = $state(false);
	$effect(() => {
		if (!isSmallScreen.current) {
			showMap = true;
		}
	});
	$effect(() => {
		if (activeTab == 'isochrones') {
			colorMode = 'none';
		}
	});

	let theme: 'light' | 'dark' = $derived.by(() => {
		if (hasDark) return 'dark';
		if (hasLight) return 'light';
		return new MediaQuery('(prefers-color-scheme: dark)').current ? 'dark' : 'light';
	});
	$effect(() => {
		if (theme === 'dark') {
			document.documentElement.classList.add('dark');
		} else {
			document.documentElement.classList.remove('dark');
		}
	});

	let withHillshades = $state(false);
	let center = $state.raw<[number, number]>([2.258882912876089, 48.72559118651327]);
	let level = $state(0);
	let zoom = $state(15);
	let bounds = $state<maplibregl.LngLatBoundsLike>();
	let bearing = $state(0);
	let map = $state<maplibregl.Map>();
	let style = $derived(
		browser
			? getStyle(
					theme,
					level,
					window.location.origin + window.location.pathname,
					client.getConfig().baseUrl
						? client.getConfig().baseUrl + '/'
						: window.location.origin + window.location.pathname,
					withHillshades
				)
			: undefined
	);

	const geolocate = new maplibregl.GeolocateControl({
		positionOptions: {
			enableHighAccuracy: true
		},
		showAccuracyCircle: false,
		trackUserLocation: true
	});

	const getLocation = () => {
		geolocate.trigger();
	};

	const loadInitialData = async () => {
		if (initialLoading) return;
		initialLoading = true;
		try {
			const { data, error, response } = await initial();
			if (error || !data) {
				initialError = {
					message:
						(typeof error === 'string' ? error : error?.error) || initialRequestError.requestFailed,
					status: response?.status
				};
				return;
			}
			if (response?.headers.has('Link')) {
				dataAttributionLink = response.headers
					.get('Link')!
					.replace(/^<(.*)>; rel="license"$/, '$1');
			}
			if (!dataLoaded) {
				center = [data.lon, data.lat];
				zoom = data.zoom;
			}
			serverConfig = data.serverConfig;
			initialError = undefined;
		} catch (error) {
			console.error('Failed to load initial map data (/api/v1/map/initial):', error);
			initialError = { message: initialRequestError.requestFailed, status: undefined };
		} finally {
			dataLoaded = true;
			initialLoading = false;
		}
	};

	onMount(async () => {
		loadInitialData();
		await tick();
		applyPageStateFromURL();
	});

	// Navigate to the connection detail of an itinerary. Reflects the itinerary ID
	// and all parameters used to reconstruct (refresh) it in the URL query string
	// so that the view can be restored / shared via the URL.
	const onSelectItinerary = (itinerary: Itinerary, replace: boolean = false) => {
		pushStateWithQueryString(
			itinerary.id
				? {
						itineraryId: itinerary.id,
						fromName: from.label || undefined,
						toName: to.label || undefined,
						fromPos: toPosString(from),
						toPos: toPosString(to),
						joinInterlinedLegs: false,
						detailedLegs: true,
						detailedTransfers: true,
						withFares: true,
						numLegAlternatives: 3,
						language: [language],
						...refreshLegAlternativeParams
					}
				: {},
			{
				selectedItinerary: itinerary,
				scrollY: undefined,
				selectedStop: replace ? undefined : page.state.selectedStop,
				tripId: replace ? undefined : page.state.tripId,
				activeTab: 'connections'
			},
			replace
		);
	};

	// Reconstruct an itinerary from an itinerary ID using the refresh parameters
	// found in the current URL, then show it in the connection detail view.
	const onShowItineraryId = async (itineraryId: string, replace: boolean = false) => {
		const boolParam = (key: string): boolean | undefined => {
			const v = urlParams?.get(key);
			return v == null ? undefined : v === 'true'; // absent = undefined
		};
		const arrParam = (key: string): string[] | undefined => {
			const a = getUrlArray(key);
			return a.length ? a : undefined; // absent = undefined
		};
		const transitModesUrl = getUrlArray('transitModes');
		const query = {
			itineraryId,
			requireDisplayNameMatch: boolParam('requireDisplayNameMatch'),
			joinInterlinedLegs: boolParam('joinInterlinedLegs'),
			detailedTransfers: boolParam('detailedTransfers'),
			detailedLegs: boolParam('detailedLegs'),
			withFares: boolParam('withFares'),
			withScheduledSkippedStops: boolParam('withScheduledSkippedStops'),
			numLegAlternatives: parseIntOr(urlParams?.get('numLegAlternatives'), undefined),
			language: getUrlArray('language', [language]),
			transitModes: transitModesUrl.length ? (transitModesUrl as Mode[]) : undefined,
			pedestrianProfile: (urlParams?.get('pedestrianProfile') ?? undefined) as
				PedestrianProfile | undefined,
			useRoutedTransfers: boolParam('useRoutedTransfers'),
			requireBikeTransport: boolParam('requireBikeTransport'),
			requireCarTransport: boolParam('requireCarTransport'),
			noCompulsoryReservation: boolParam('noCompulsoryReservation'),
			preTransitModes: arrParam('preTransitModes') as Mode[] | undefined,
			postTransitModes: arrParam('postTransitModes') as Mode[] | undefined,
			preTransitRentalFormFactors: arrParam('preTransitRentalFormFactors') as
				RentalFormFactor[] | undefined,
			postTransitRentalFormFactors: arrParam('postTransitRentalFormFactors') as
				RentalFormFactor[] | undefined,
			preTransitRentalProviderGroups: arrParam('preTransitRentalProviderGroups'),
			postTransitRentalProviderGroups: arrParam('postTransitRentalProviderGroups'),
			ignorePreTransitRentalReturnConstraints: boolParam('ignorePreTransitRentalReturnConstraints'),
			ignorePostTransitRentalReturnConstraints: boolParam(
				'ignorePostTransitRentalReturnConstraints'
			),
			elevationCosts: (urlParams?.get('elevationCosts') ?? undefined) as ElevationCosts | undefined,
			cyclingSpeed: parseFloatOr(urlParams?.get('cyclingSpeed'), undefined),
			pedestrianSpeed: parseFloatOr(urlParams?.get('pedestrianSpeed'), undefined),
			maxMatchingDistance: parseIntOr(urlParams?.get('maxMatchingDistance'), undefined),
			maxPreTransitTime: parseIntOr(urlParams?.get('maxPreTransitTime'), undefined),
			maxPostTransitTime: parseIntOr(urlParams?.get('maxPostTransitTime'), undefined),
			maxDirectTime: parseIntOr(urlParams?.get('maxDirectTime'), undefined)
		};

		const { data: itinerary, error } = await refreshItinerary({ query });
		if (error) {
			console.log(error);
			alert(String((error as Record<string, unknown>).error?.toString() ?? error));
			return;
		}
		updateItinerary(itinerary!, from, to);

		// Populate the search mask (from / to / time) from the reconstructed
		// connection so that editing it (e.g. changing the time) triggers a new
		// plan search via baseQuery, just like a regular search would.
		const legs = itinerary!.legs;
		if (legs.length > 0) {
			const placeToLocation = (p: Place): Location => ({
				label: p.name,
				match: {
					lat: p.lat,
					lon: p.lon,
					level: p.level ?? 0,
					id: p.stopId ?? '',
					areas: [],
					type: p.stopId ? 'STOP' : 'PLACE',
					name: p.name,
					tokens: [],
					score: 0
				}
			});
			from = placeToLocation(legs[0].from);
			to = placeToLocation(legs[legs.length - 1].to);
			time = wholeMinute(new Date(arriveBy ? itinerary!.endTime : itinerary!.startTime));

			// Suppress the initial auto-search.
			lastPlanQuery = baseQuery;
		}

		pushStateWithQueryString(
			{
				...query,
				fromName: from.label || undefined,
				toName: to.label || undefined,
				fromPos: toPosString(from),
				toPos: toPosString(to)
			},
			{
				selectedItinerary: itinerary,
				selectedStop: replace ? undefined : page.state.selectedStop,
				tripId: replace ? undefined : page.state.tripId,
				activeTab: 'connections'
			},
			replace
		);
	};

	const applyPageStateFromURL = () => {
		if (browser && urlParams) {
			const tripId = urlParams.get('tripId');
			if (tripId !== null) {
				onClickTrip(tripId, true);
			}

			const stopId = urlParams.get('stopId');
			if (stopId !== null) {
				const time = urlParams.has('time') ? new Date(urlParams.get('time')!) : new Date();
				onClickStop(
					'',
					stopId,
					time,
					urlParams.get('stopArriveBy') == 'true',
					true,
					urlParams.get('exactRadius') == 'true'
				);
			}

			const itineraryId = urlParams.get('itineraryId');
			if (itineraryId !== null) {
				onShowItineraryId(itineraryId, true);
			}
		}
	};

	function parseIntOr<T>(s: string | null | undefined, d: T): T | number {
		if (s) {
			const v = parseInt(s);
			return isNaN(v) ? d : v;
		} else {
			return d;
		}
	}

	function parseFloatOr<T>(s: string | null | undefined, d: T): T | number {
		if (s) {
			const v = parseFloat(s);
			return isNaN(v) ? d : v;
		} else {
			return d;
		}
	}

	const wholeMinute = (d: Date) => new Date(Math.floor(d.getTime() / 60000) * 60000);

	let advancedOptionsOpen = $state<boolean>(false);
	let isochronesAdvancedOptionsOpen = $state<boolean>(false);
	let fromMarker = $state<maplibregl.Marker>();
	let toMarker = $state<maplibregl.Marker>();
	let oneMarker = $state<maplibregl.Marker>();
	let stopMarker = $state<maplibregl.Marker>();
	let from = $state<Location>(
		parseLocation(
			urlParams?.get('fromPlace'),
			urlParams?.get('fromName'),
			urlParams?.get('fromPos')
		)
	);
	let to = $state<Location>(
		parseLocation(urlParams?.get('toPlace'), urlParams?.get('toName'), urlParams?.get('toPos'))
	);
	let one = $state<Location>(
		parseLocation(urlParams?.get('one'), urlParams?.get('oneName'), urlParams?.get('onePos'))
	);
	let stop = $state<Location>();
	let viaParam = getUrlArray('via');
	let viaLabels = $state(
		urlParams?.has('viaLabel0')
			? Array.from({ length: viaParam.length }).reduce<Record<string, string>>((acc, _, i) => {
					acc[`viaLabel${i}`] = urlParams?.get(`viaLabel${i}`) ?? '';
					return acc;
				}, {})
			: {}
	);
	let via = $state(
		urlParams?.has('via')
			? viaParam.map((str, i) =>
					parseLocation(str, viaLabels[`viaLabel${i}`], urlParams?.get(`viaPos${i}`))
				)
			: undefined
	);
	// Old URLs carry no position for via stops -> no marker.
	const hasPosition = (l: Location) => !!l.match && (l.match.lat !== 0 || l.match.lon !== 0);
	let viaMinimumStay = $state(
		urlParams?.has('via') ? getUrlArray('viaMinimumStay').map((s) => parseIntOr(s, 0)) : undefined
	);
	let time = $state<Date>(wholeMinute(new Date(urlParams?.get('time') || Date.now())));
	let timetableView = $state(urlParams?.get('timetableView') != 'false');
	let searchWindow = $state(
		urlParams?.get('searchWindow')
			? parseInt(urlParams.get('searchWindow')!)
			: defaultQuery.searchWindow
	);
	let numItineraries = $state(
		urlParams?.get('numItineraries')
			? parseIntOr(urlParams.get('numItineraries'), defaultQuery.numItineraries)
			: defaultQuery.numItineraries
	);
	let maxItineraries = $state(
		urlParams?.get('maxItineraries')
			? parseIntOr(urlParams.get('maxItineraries'), undefined)
			: undefined
	);
	let arriveBy = $state<boolean>(urlParams?.get('arriveBy') == 'true');
	let useRoutedTransfers = $state(
		urlParams?.get('useRoutedTransfers') == 'true' || defaultQuery.useRoutedTransfers
	);
	let pedestrianProfile = $state<PedestrianProfile>(
		(urlParams?.has('pedestrianProfile')
			? urlParams.get('pedestrianProfile')
			: defaultQuery.pedestrianProfile) as PedestrianProfile
	);
	let pedestrianSpeed = $state(parseFloatOr(urlParams?.get('pedestrianSpeed'), undefined)) as
		PedestrianSpeed | undefined;
	let cyclingSpeed = $state(
		parseFloatOr(urlParams?.get('cyclingSpeed'), defaultQuery.cyclingSpeed)
	) as CyclingSpeed;
	let requireBikeTransport = $state(urlParams?.get('requireBikeTransport') == 'true');
	let requireCarTransport = $state(urlParams?.get('requireCarTransport') == 'true');
	let noCompulsoryReservation = $state(urlParams?.get('noCompulsoryReservation') == 'true');
	let minimizeNonTransit = $state(urlParams?.get('minimizeNonTransit') != 'false');
	let minimizeModeSwitches = $state(urlParams?.get('minimizeModeSwitches') != 'false');
	let avoidModes = $state<Mode[]>(getUrlArray('avoidModes') as Mode[]);
	let transitModes = $state<Mode[]>(
		getUrlArray('transitModes', defaultQuery.transitModes) as Mode[]
	);
	let preTransitModes = $state<PrePostDirectMode[]>(
		getPrePostDirectModes(
			getUrlArray('preTransitModes', defaultQuery.preTransitModes) as Mode[],
			getUrlArray('preTransitRentalFormFactors') as RentalFormFactor[]
		)
	);
	let postTransitModes = $state<PrePostDirectMode[]>(
		getPrePostDirectModes(
			getUrlArray('postTransitModes', defaultQuery.postTransitModes) as Mode[],
			getUrlArray('postTransitRentalFormFactors') as RentalFormFactor[]
		)
	);
	let directModes = $state<PrePostDirectMode[]>(
		getPrePostDirectModes(
			getUrlArray('directModes', defaultQuery.directModes) as Mode[],
			getUrlArray('directRentalFormFactors') as RentalFormFactor[]
		)
	);
	let preTransitProviderGroups = $state<string[]>(getUrlArray('preTransitRentalProviderGroups'));
	let postTransitProviderGroups = $state<string[]>(getUrlArray('postTransitRentalProviderGroups'));
	let directProviderGroups = $state<string[]>(getUrlArray('directRentalProviderGroups'));
	let elevationCosts = $state<ElevationCosts>(
		(urlParams?.get('elevationCosts') ?? 'NONE') as ElevationCosts
	);
	let maxTransfers = $state<number>(
		parseIntOr(urlParams?.get('maxTransfers'), defaultQuery.maxTransfers)
	);
	let maxTravelTime = $derived<number>(
		parseIntOr(
			urlParams?.get('maxTravelTime'),
			Math.min(
				60 * oneToAllDefaults.maxTravelTime,
				60 * (serverConfig?.maxOneToAllTravelTimeLimit ?? Infinity)
			)
		)
	);
	let maxPreTransitTime = $derived<number>(
		parseIntOr(
			urlParams?.get('maxPreTransitTime'),
			Math.min(defaultQuery.maxPreTransitTime, serverConfig?.maxPrePostTransitTimeLimit ?? Infinity)
		)
	);
	let maxPostTransitTime = $derived<number>(
		parseIntOr(
			urlParams?.get('maxPostTransitTime'),
			Math.min(
				defaultQuery.maxPostTransitTime,
				serverConfig?.maxPrePostTransitTimeLimit ?? Infinity
			)
		)
	);
	let maxDirectTime = $derived<number>(
		parseIntOr(
			urlParams?.get('maxDirectTime'),
			Math.min(defaultQuery.maxDirectTime, serverConfig?.maxDirectTimeLimit ?? Infinity)
		)
	);
	let transferTimeFactor = $state(
		parseFloatOr(urlParams?.get('transferTimeFactor'), defaultQuery.transferTimeFactor)
	);
	let additionalTransferTime = $state(
		parseIntOr(urlParams?.get('additionalTransferTime'), defaultQuery.additionalTransferTime)
	);
	let ignorePreTransitRentalReturnConstraints = $state(
		urlParams?.get('ignorePreTransitRentalReturnConstraints') == 'true'
	);
	let ignorePostTransitRentalReturnConstraints = $state(
		urlParams?.get('ignorePostTransitRentalReturnConstraints') == 'true'
	);
	let ignoreDirectRentalReturnConstraints = $state(
		urlParams?.get('ignoreDirectRentalReturnConstraints') == 'true'
	);
	let vehicleHeight = $state<number>(
		parseFloatOr(urlParams?.get('vehicleHeight'), defaultQuery.vehicleHeight)
	);
	let vehicleWidth = $state<number>(
		parseFloatOr(urlParams?.get('vehicleWidth'), defaultQuery.vehicleWidth)
	);
	let vehicleLength = $state<number>(
		parseFloatOr(urlParams?.get('vehicleLength'), defaultQuery.vehicleLength)
	);
	let vehicleWeight = $state<number>(
		parseFloatOr(urlParams?.get('vehicleWeight'), defaultQuery.vehicleWeight)
	);
	let vehicleHazmat = $state(urlParams?.get('vehicleHazmat') == 'true');
	let vehicleHazmatWater = $state(urlParams?.get('vehicleHazmatWater') == 'true');
	let vehicleAxleCount = $state<number>(
		parseIntOr(urlParams?.get('vehicleAxleCount'), defaultQuery.vehicleAxleCount)
	);
	let vehicleAxleLoad = $state<number>(
		parseFloatOr(urlParams?.get('vehicleAxleLoad'), defaultQuery.vehicleAxleLoad)
	);
	let vehicleTrailer = $state(
		urlParams?.get('vehicleTrailer') === null
			? defaultQuery.vehicleTrailer
			: urlParams?.get('vehicleTrailer') == 'true'
	);
	let vehicleTopSpeed = $state<number>(
		parseIntOr(urlParams?.get('vehicleTopSpeed'), defaultQuery.vehicleTopSpeed)
	);
	let vehicleLezAccess = $state(
		urlParams?.get('vehicleLezAccess') === null
			? defaultQuery.vehicleLezAccess
			: urlParams?.get('vehicleLezAccess') == 'true'
	);
	let slowDirect = $state(urlParams?.get('slowDirect') == 'true');

	let stopsTransitModes = $state<Mode[]>(possibleTransitModes);

	let isochronesData = $state<IsochronesPos[]>([]);
	let isochronesOptions = $state<IsochronesOptions>({
		opacity: parseIntOr(urlParams?.get('isochronesOpacity'), defaultQuery.isochronesOpacity),
		status: 'DONE',
		errorMessage: undefined,
		errorCode: undefined
	});

	const toPlaceString = (l: Location) => {
		if (l.match?.type === 'STOP') {
			return l.match.id;
		} else if (l.match?.level) {
			return `${lngLatToStr(l.match!)},${l.match.level}`;
		} else {
			return `${lngLatToStr(l.match!)}`;
		}
	};

	// Stops go into the query as a plain ID, so the URL alone would not say where
	// they are and the marker could not be restored after a reload.
	const toPosString = (l: Location | undefined) =>
		l?.match?.type === 'STOP' && (l.match.lat != 0 || l.match.lon != 0)
			? lngLatToStr(l.match)
			: undefined;

	const providerGroupsForQuery = (modes: PrePostDirectMode[], groups: string[]): string[] => {
		if (!modes.some((mode) => mode.startsWith('RENTAL_'))) {
			return [];
		}
		return Array.from(new Set(groups));
	};

	const includeHgvOptions = (...modeGroups: Array<PrePostDirectMode[] | undefined>) =>
		modeGroups.some((modes) => modes?.includes('HGV'));

	let queryTransitModes = $derived(
		(transitModes.length == possibleTransitModes.length
			? defaultQuery.transitModes
			: transitModes) as Mode[]
	);

	let baseQuery = $derived(
		from.match && to.match && !advancedOptionsOpen
			? ({
					query: {
						time: time.toISOString(),
						fromPlace: toPlaceString(from),
						toPlace: toPlaceString(to),
						arriveBy,
						timetableView,
						searchWindow,
						numItineraries,
						maxItineraries,
						withFares: true,
						numLegAlternatives: 3,
						slowDirect,
						fastestDirectFactor: 10,
						pedestrianProfile,
						joinInterlinedLegs: false,
						transitModes: queryTransitModes,
						preTransitModes: prePostModesToModes(preTransitModes),
						postTransitModes: prePostModesToModes(postTransitModes),
						directModes: prePostModesToModes(directModes),
						preTransitRentalFormFactors: getFormFactors(preTransitModes),
						postTransitRentalFormFactors: getFormFactors(postTransitModes),
						directRentalFormFactors: getFormFactors(directModes),
						preTransitRentalProviderGroups: providerGroupsForQuery(
							preTransitModes,
							preTransitProviderGroups
						),
						postTransitRentalProviderGroups: providerGroupsForQuery(
							postTransitModes,
							postTransitProviderGroups
						),
						directRentalProviderGroups: providerGroupsForQuery(directModes, directProviderGroups),
						requireBikeTransport,
						requireCarTransport,
						noCompulsoryReservation,
						minimizeNonTransit,
						minimizeModeSwitches,
						avoidModes,
						elevationCosts,
						useRoutedTransfers,
						maxTransfers: maxTransfers,
						additionalTransferTime,
						cyclingSpeed,
						pedestrianSpeed,
						transferTimeFactor,
						maxMatchingDistance: pedestrianProfile == 'WHEELCHAIR' ? 8 : 250,
						maxPreTransitTime,
						maxPostTransitTime,
						maxDirectTime,
						ignorePreTransitRentalReturnConstraints,
						ignorePostTransitRentalReturnConstraints,
						ignoreDirectRentalReturnConstraints,
						...(includeHgvOptions(preTransitModes, postTransitModes, directModes)
							? {
									vehicleHeight,
									vehicleWidth,
									vehicleLength,
									vehicleWeight,
									vehicleHazmat,
									vehicleHazmatWater,
									vehicleAxleCount,
									vehicleAxleLoad,
									vehicleTrailer,
									vehicleTopSpeed,
									vehicleLezAccess
								}
							: {}),
						via: via ? via.map((v) => v.match?.id) : undefined,
						viaMinimumStay
					} as PlanData['query']
				} as PlanData)
			: undefined
	);

	let refreshLegAlternativeParams = $derived({
		transitModes: queryTransitModes,
		pedestrianProfile,
		useRoutedTransfers,
		requireBikeTransport,
		requireCarTransport,
		noCompulsoryReservation,
		preTransitModes: prePostModesToModes(preTransitModes),
		postTransitModes: prePostModesToModes(postTransitModes),
		preTransitRentalFormFactors: getFormFactors(preTransitModes),
		postTransitRentalFormFactors: getFormFactors(postTransitModes),
		preTransitRentalProviderGroups: providerGroupsForQuery(
			preTransitModes,
			preTransitProviderGroups
		),
		postTransitRentalProviderGroups: providerGroupsForQuery(
			postTransitModes,
			postTransitProviderGroups
		),
		ignorePreTransitRentalReturnConstraints,
		ignorePostTransitRentalReturnConstraints,
		elevationCosts,
		cyclingSpeed,
		pedestrianSpeed,
		maxMatchingDistance: pedestrianProfile == 'WHEELCHAIR' ? 8 : 250,
		maxPreTransitTime,
		maxPostTransitTime
	});

	let isochronesQuery = $derived(
		one?.match && !isochronesAdvancedOptionsOpen
			? ({
					query: {
						one: toPlaceString(one),
						maxTravelTime: Math.ceil(maxTravelTime / 60),
						time: time.toISOString(),
						transitModes: queryTransitModes,
						maxTransfers,
						arriveBy,
						cyclingSpeed,
						pedestrianSpeed,
						transferTimeFactor,
						additionalTransferTime,
						useRoutedTransfers,
						pedestrianProfile,
						requireBikeTransport,
						requireCarTransport,
						noCompulsoryReservation,
						preTransitModes: prePostModesToModes(preTransitModes),
						postTransitModes: prePostModesToModes(postTransitModes),
						maxPreTransitTime,
						maxPostTransitTime,
						elevationCosts,
						maxMatchingDistance: pedestrianProfile == 'WHEELCHAIR' ? 8 : 250,
						ignorePreTransitRentalReturnConstraints,
						ignorePostTransitRentalReturnConstraints,
						...(includeHgvOptions(preTransitModes, postTransitModes)
							? {
									vehicleHeight,
									vehicleWidth,
									vehicleLength,
									vehicleWeight,
									vehicleHazmat,
									vehicleHazmatWater,
									vehicleAxleCount,
									vehicleAxleLoad,
									vehicleTrailer,
									vehicleTopSpeed,
									vehicleLezAccess
								}
							: {})
					}
				} satisfies Parameters<typeof oneToAll>[0])
			: undefined
	);

	let searchDebounceTimer: ReturnType<typeof setTimeout>;
	const searchDebounceMs = 400;
	let baseResponse = $state<Promise<PlanResponse>>();
	let routingResponses = $state<Array<Promise<PlanResponse>>>([]);
	let stopNameFromResponse = $state<string>('');
	let refreshingItinerary = $state(false);
	let pageTitle = $derived(
		getPageTitle(
			{
				activeTab,
				from,
				to,
				one,
				selectedStop: page.state.selectedStop,
				stopArriveBy: page.state.stopArriveBy,
				stopName: stopNameFromResponse || page.state.selectedStop?.name,
				selectedItinerary: page.state.selectedItinerary
			},
			t
		)
	);

	const refreshSelectedItinerary = async () => {
		const itineraryId = page.state.selectedItinerary?.id;
		if (!itineraryId || refreshingItinerary) {
			return;
		}

		refreshingItinerary = true;
		try {
			const { data: refreshed, error } = await refreshItinerary({
				query: {
					itineraryId,
					joinInterlinedLegs: false,
					detailedLegs: true,
					detailedTransfers: true,
					withFares: true,
					numLegAlternatives: 3,
					language: [language],
					...refreshLegAlternativeParams
				}
			});

			if (error) {
				console.log(error);
				alert(String((error as Record<string, unknown>).error?.toString() ?? error));
				return;
			}
			if (refreshed && page.state.selectedItinerary?.id === itineraryId) {
				updateItinerary(refreshed, from, to);
				replaceState('', {
					...page.state,
					selectedItinerary: refreshed
				});
			}
		} catch (e) {
			console.log(e);
			alert(String(e));
		} finally {
			refreshingItinerary = false;
		}
	};

	const baseSearch = (baseQuery: PlanData) => {
		const base = plan(baseQuery).then(preprocessItinerary(from, to));
		const q = baseQuery.query;
		baseResponse = base;
		routingResponses = [base];
		pushStateWithQueryString(
			{
				...q,
				...(q.fromPlace == from.label ? {} : { fromName: from.label }),
				...(q.toPlace == to.label ? {} : { toName: to.label }),
				fromPos: toPosString(from),
				toPos: toPosString(to),
				...viaLabels,
				...Object.fromEntries((via ?? []).map((v, i) => [`viaPos${i}`, toPosString(v)]))
			},
			{ activeTab: 'connections' },
			true
		);
	};

	const sameQuery = (a: { query: unknown } | undefined, b: { query: unknown } | undefined) =>
		JSON.stringify(a?.query) === JSON.stringify(b?.query);

	$effect(() => {
		if (baseQuery && !sameQuery(baseQuery, lastPlanQuery) && activeTab == 'connections') {
			const q = baseQuery;
			const timeChanged = lastPlanQuery != undefined && lastPlanQuery.query.time != q.query.time;
			lastPlanQuery = q;
			clearTimeout(searchDebounceTimer);
			if (timeChanged) {
				searchDebounceTimer = setTimeout(() => baseSearch(q), searchDebounceMs);
			} else {
				baseSearch(q);
			}
		}
	});
	let isochronesQueryTimeout: ReturnType<typeof setTimeout>;
	$effect(() => {
		if (isochronesQuery && activeTab == 'isochrones') {
			const isochronesOpacity = isochronesOptions.opacity;
			if (!sameQuery(isochronesQuery, lastOneToAllQuery)) {
				lastOneToAllQuery = isochronesQuery;
				clearTimeout(isochronesQueryTimeout);
				isochronesOptions.status = 'WORKING';
				isochronesOptions.errorMessage = undefined;
				isochronesQueryTimeout = setTimeout(async () => {
					try {
						const { data, error, response } = await oneToAll(isochronesQuery);
						if (error) {
							isochronesOptions.status = 'FAILED';
							isochronesOptions.errorCode = response.status;
							isochronesOptions.errorMessage = error.error;
							return;
						}
						const all = data!.all!.map((p: ReachablePlace) => {
							return {
								lat: p.place?.lat,
								lng: p.place?.lon,
								seconds: maxTravelTime - 60 * (p.duration ?? 0),
								name: p.place?.name
							} as IsochronesPos;
						});

						isochronesData = [...all];
						isochronesOptions.status = isochronesData.length == 0 ? 'EMPTY' : 'DONE';
					} catch (e) {
						isochronesOptions.status = 'FAILED';
						isochronesOptions.errorMessage = String(e);
						isochronesOptions.errorCode = 404;
					}
				}, searchDebounceMs);
			}
			untrack(() => {
				const q = isochronesQuery.query;
				pushStateWithQueryString(
					{
						...q,
						...(q.one == one.label ? {} : { oneName: one.label }),
						onePos: toPosString(one),
						maxTravelTime:
							q.maxTravelTime === oneToAllDefaults.maxTravelTime
								? undefined
								: q.maxTravelTime! * 60,
						isochronesOpacity:
							isochronesOpacity === defaultQuery.isochronesOpacity ? undefined : isochronesOpacity
					},
					{ activeTab: 'isochrones' },
					true
				);
			});
		}
	});

	if (browser) {
		addEventListener('paste', (event: ClipboardEvent) => {
			const paste = event.clipboardData!.getData('text');
			const json = JSON.parse(paste);
			console.log('paste: ', json);
			const response = new Promise<PlanResponse>((resolve, _) => {
				resolve(json as PlanResponse);
			});
			baseResponse = response;
			routingResponses = [response];
		});
	}

	const isInView = (box: maplibregl.LngLatBounds, map: maplibregl.Map) =>
		map.getBounds().intersects(box);

	const flyToItineraries = (itineraries: Itinerary[], map: maplibregl.Map) => {
		const start = maplibregl.LngLat.convert(itineraries[0].legs[0].from);
		const box = new maplibregl.LngLatBounds(start, start);
		itineraries.forEach((i) => {
			i.legs.forEach((l) => {
				box.extend(l.from);
				box.extend(l.to);
				l.intermediateStops?.forEach((x) => {
					box.extend(x);
				});
			});
		});
		if (isInView(box, map)) {
			return;
		}
		map.flyTo({
			...map.cameraForBounds(box, {
				padding: {
					top: 96,
					right: 96,
					bottom: isSmallScreen.current ? window.innerHeight * 0.3 : 96,
					left: isSmallScreen.current ? 96 : 640
				}
			})
		});
	};

	let lastFlownTo: Match | undefined = undefined;
	const flyToLocation = (location: Location, zoom: number = 18) => {
		if (!map || !location.match || location.match == lastFlownTo) {
			return;
		}
		lastFlownTo = location.match;
		const center = maplibregl.LngLat.convert(location.match);
		if (isInView(new maplibregl.LngLatBounds(center, center), map)) {
			return;
		}
		map.flyTo({ center, zoom });
	};

	// Show the whole reachable area instead of zooming onto the start position.
	// A few long distance stops can reach much further than everything else, so
	// the outermost places are trimmed away before fitting.
	const ISOCHRONES_FIT_TRIM = 0.02;
	const isochronesBounds = (data: IsochronesPos[]) => {
		const lngs = data.map((p) => p.lng).sort((a, b) => a - b);
		const lats = data.map((p) => p.lat).sort((a, b) => a - b);
		const lo = Math.floor(lngs.length * ISOCHRONES_FIT_TRIM);
		const hi = lngs.length - 1 - lo;
		return lo < hi
			? new maplibregl.LngLatBounds([lngs[lo], lats[lo]], [lngs[hi], lats[hi]])
			: new maplibregl.LngLatBounds(
					[lngs[0], lats[0]],
					[lngs[lngs.length - 1], lats[lats.length - 1]]
				);
	};

	let lastFittedIsochrones: IsochronesPos[] | undefined = undefined;
	const flyToIsochrones = (data: IsochronesPos[], map: maplibregl.Map) => {
		if (data === lastFittedIsochrones) {
			return;
		}
		lastFittedIsochrones = data;
		const box = isochronesBounds(data);
		if (isInView(box, map)) {
			return;
		}
		const camera = map.cameraForBounds(box, {
			maxZoom: 15, // keeps a single reachable place from zooming to street level
			padding: {
				top: 96,
				right: 96,
				bottom: isSmallScreen.current ? window.innerHeight * 0.3 : 96,
				left: isSmallScreen.current ? 96 : 640
			}
		});
		if (camera) {
			map.flyTo(camera);
		}
	};

	const flyToSelectedItinerary = () => {
		if (page.state.selectedItinerary && map) {
			flyToItineraries([page.state.selectedItinerary], map);
		}
	};

	$effect(() => {
		if (map) {
			map.addControl(geolocate);
		}
	});

	$effect(() => {
		if (map) {
			if (page.state.selectedItinerary && activeTab == 'connections') {
				flyToSelectedItinerary();
			} else if (activeTab == 'departures' && stop && stop.match) {
				flyToLocation(stop);
			} else if (activeTab == 'isochrones' && one && one.match) {
				if (isochronesData.length != 0) {
					flyToIsochrones(isochronesData, map);
				} else if (isochronesOptions.status == 'EMPTY' || isochronesOptions.status == 'FAILED') {
					// Nothing to fit: at least show the surroundings of the start.
					flyToLocation(one, 13);
				}
			}
		}
	});

	$effect(() => {
		if (!map || activeTab != 'connections' || !baseQuery) {
			return;
		}
		Promise.all(routingResponses).then((responses) => {
			if (map) {
				let it = responses.flatMap((response) => response.itineraries);
				if (it.length !== 0) {
					flyToItineraries(it, map);
				}
			}
		});
	});
	type CloseFn = () => void;
</script>

<svelte:head>
	<title>{pageTitle}</title>
</svelte:head>

{#snippet contextMenu(e: maplibregl.MapMouseEvent, close: CloseFn)}
	{#if activeTab == 'isochrones'}
		<Button
			variant="outline"
			onclick={() => {
				one = posToLocation(e.lngLat, zoom > LEVEL_MIN_ZOOM ? level : undefined);
				oneMarker?.setLngLat(one.match!);
				close();
			}}
		>
			{t.position}
		</Button>
	{/if}
	<Button
		variant="outline"
		onclick={() => {
			from = posToLocation(e.lngLat, zoom > LEVEL_MIN_ZOOM ? level : undefined);
			fromMarker?.setLngLat(from.match!);
			setActiveTab('connections');
			close();
		}}
	>
		From
	</Button>
	<Button
		variant="outline"
		onclick={() => {
			to = posToLocation(e.lngLat, zoom > LEVEL_MIN_ZOOM ? level : undefined);
			toMarker?.setLngLat(to.match!);
			setActiveTab('connections');
			close();
		}}
	>
		To
	</Button>
{/snippet}
{#snippet resultContent()}
	<Control class="min-h-0 shrink-0 overflow-hidden">
		<Tabs.Root
			bind:value={() => activeTab, setActiveTab}
			class="flex h-full min-h-0 max-h-[97dvh] max-w-full w-[520px] flex-col overflow-hidden"
		>
			<Tabs.List class="grid shrink-0 grid-cols-3">
				<Tabs.Trigger value="connections">{t.connections}</Tabs.Trigger>
				<Tabs.Trigger value="departures">
					{page.state.stopArriveBy ? t.arrivals : t.departures}
				</Tabs.Trigger>
				<Tabs.Trigger value="isochrones">{t.isochrones.title}</Tabs.Trigger>
			</Tabs.List>
			<Tabs.Content value="connections" class="min-h-0 overflow-hidden">
				<Card class="max-h-[calc(97dvh-2.5rem)] overflow-hidden bg-background rounded-lg">
					<SearchMask
						geocodingBiasPlace={center}
						{serverConfig}
						bind:advancedOptionsOpen
						bind:from
						bind:to
						bind:time
						bind:arriveBy
						bind:useRoutedTransfers
						bind:maxTransfers
						bind:pedestrianProfile
						bind:requireCarTransport
						bind:requireBikeTransport
						bind:noCompulsoryReservation
						bind:minimizeNonTransit
						bind:minimizeModeSwitches
						bind:avoidModes
						bind:transitModes
						bind:preTransitModes
						bind:postTransitModes
						bind:directModes
						bind:elevationCosts
						bind:maxPreTransitTime
						bind:maxPostTransitTime
						bind:maxDirectTime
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
						bind:transferTimeFactor
						{hasDebug}
					/>
				</Card>
			</Tabs.Content>
			<Tabs.Content value="departures" class="min-h-0 overflow-hidden">
				<Card
					class="max-h-[calc(97dvh-2.5rem)] overflow-y-auto overflow-x-hidden bg-background rounded-lg"
				>
					<DeparturesMask bind:modes={stopsTransitModes} />
				</Card>
			</Tabs.Content>
			<Tabs.Content value="isochrones" class="min-h-0 overflow-hidden">
				<Card class="max-h-[calc(97dvh-2.5rem)] overflow-hidden bg-background rounded-lg">
					<IsochronesMask
						bind:advancedOptionsOpen={isochronesAdvancedOptionsOpen}
						bind:one
						{serverConfig}
						bind:maxTravelTime
						geocodingBiasPlace={center}
						bind:time
						bind:useRoutedTransfers
						bind:pedestrianProfile
						bind:requireCarTransport
						bind:requireBikeTransport
						bind:noCompulsoryReservation
						bind:transitModes
						bind:maxTransfers
						bind:preTransitModes
						bind:postTransitModes
						bind:additionalTransferTime
						bind:transferTimeFactor
						bind:cyclingSpeed
						bind:pedestrianSpeed
						bind:maxPreTransitTime
						bind:maxPostTransitTime
						bind:arriveBy
						bind:elevationCosts
						bind:ignorePreTransitRentalReturnConstraints
						bind:ignorePostTransitRentalReturnConstraints
						bind:options={isochronesOptions}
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
						{hasDebug}
					/>
				</Card>
			</Tabs.Content>
		</Tabs.Root>
	</Control>

	{#if activeTab == 'connections' && routingResponses.length !== 0 && !page.state.selectedItinerary}
		<Control class="min-h-0 md:flex md:flex-col md:mb-2} ">
			<Card
				class="scrollable w-[520px] h-full md:h-[70vh] {isSmallScreen.current
					? 'border-0 shadow-none'
					: ''} overflow-x-hidden bg-background rounded-lg mb-2"
			>
				<ItineraryList
					{baseResponse}
					{routingResponses}
					{baseQuery}
					selectItinerary={(selectedItinerary) => {
						onSelectItinerary(selectedItinerary);
					}}
					updateStartDest={preprocessItinerary(from, to)}
				/>
			</Card>
		</Control>
		{#if showMap && !page.state.selectedItinerary}
			{#each routingResponses as r, rI (rI)}
				{#await r then r}
					{#each r.itineraries as it, i (i)}
						<ItineraryGeoJson
							itinerary={it}
							id="{rI}-{i}"
							selected={false}
							selectItinerary={() => {
								onSelectItinerary(it);
							}}
							{level}
							{theme}
						/>
					{/each}
				{/await}
			{/each}
		{/if}
	{/if}

	{#if activeTab == 'connections' && page.state.selectedItinerary}
		<Control class="min-h-0 md:mb-2 md:flex">
			<Card class="w-[520px] bg-background rounded-lg  flex flex-col mb-2">
				<div class="w-full flex justify-between items-center shadow-md pl-1 mb-1">
					<div class="ml-2 flex items-baseline gap-2">
						<h2 class="text-base font-semibold">{t.journeyDetails}</h2>
						{#if page.state.selectedItinerary.legs.length > 0}
							{@const firstLeg = page.state.selectedItinerary.legs[0]}
							<span class="text-sm text-muted-foreground">
								{formatDate(new Date(firstLeg.startTime), firstLeg.from.tz)}
							</span>
						{/if}
					</div>
					<div class="flex items-center">
						<Button
							variant="ghost"
							size="icon"
							title={t.refreshItinerary}
							aria-label={t.refreshItinerary}
							disabled={refreshingItinerary || !page.state.selectedItinerary.id}
							onclick={refreshSelectedItinerary}
						>
							<RefreshCw class={refreshingItinerary ? 'animate-spin' : ''} />
						</Button>
						<Button
							variant="ghost"
							size="icon"
							onclick={() => {
								history.back();
							}}
						>
							<X />
						</Button>
					</div>
				</div>
				<div
					class={'p-2 md:p-4 overflow-y-auto overflow-x-hidden min-h-0 ' +
						(showMap ? 'md:max-h-[60vh]' : '')}
				>
					<ConnectionDetail itinerary={page.state.selectedItinerary} />
				</div>
			</Card>
		</Control>
		{#if showMap}
			<ItineraryGeoJson itinerary={page.state.selectedItinerary} selected={true} {level} {theme} />
			<StopGeoJSON itinerary={page.state.selectedItinerary} {theme} />
		{/if}
	{/if}

	{#if activeTab == 'departures' && page.state.selectedStop}
		<Control class="min-h-0 md:mb-2">
			<Card class="w-[520px] md:max-h-[60vh] h-full bg-background rounded-lg flex flex-col mb-2">
				<div class="w-full flex justify-between items-center shadow-md pl-1 mb-1">
					<h2 class="ml-2 text-base font-semibold">
						{#if page.state.stopArriveBy}
							{t.arrivalsAt(stopNameFromResponse)}
						{:else}
							{t.departuresAt(stopNameFromResponse)}
						{/if}
					</h2>
					<Button
						variant="ghost"
						onclick={() => {
							history.back();
						}}
					>
						<X />
					</Button>
				</div>
				<div class="p-2 md:p-4 overflow-y-auto overflow-x-hidden min-h-0 md:max-h-[60vh]">
					<StopTimes
						stopId={page.state.selectedStop.stopId}
						time={page.state.selectedStop.time}
						bind:stop
						bind:stopMarker
						bind:stopNameFromResponse
						arriveBy={page.state.stopArriveBy}
						exactRadius={page.state.exactRadius}
						modes={stopsTransitModes}
					/>
				</div>
			</Card>
		</Control>
	{/if}

	{#if activeTab == 'isochrones' && one.match}
		<Control class="min-h-0 md:mb-2 {isochronesOptions.status == 'DONE' ? 'hide' : ''}">
			<Card class="w-[520px] overflow-y-auto overflow-x-hidden bg-background rounded-lg">
				<IsochronesInfo options={isochronesOptions} />
			</Card>
		</Control>
	{/if}
{/snippet}
{#if initialError}
	<div
		role="alert"
		class="fixed bottom-8 right-2 z-50 w-[min(24rem,calc(100%-1rem))] rounded-md border border-destructive/20 bg-background p-4 shadow-lg"
	>
		<p class="font-semibold text-destructive">
			{initialRequestError.title}{initialError.status ? ` (${initialError.status})` : ''}
		</p>
		<p class="my-2 break-words text-sm text-muted-foreground">{initialError.message}</p>
		<Button variant="outline" onclick={loadInitialData} disabled={initialLoading}>
			<RefreshCw />
			{initialRequestError.retry}
		</Button>
	</div>
{/if}
{#if dataLoaded}
	<Map
		bind:map
		bind:bounds
		bind:zoom
		bind:center
		bind:bearing
		class="h-dvh pt-2 overflow-clip"
		style={showMap ? style : undefined}
		shieldFill={theme === 'dark' ? 'hsl(0, 0%, 16%)' : 'hsl(0, 0%, 98%)'}
		shieldStroke={theme === 'dark' ? 'hsl(0, 0%, 30%)' : 'hsl(0, 0%, 75%)'}
		attribution={false}
	>
		{#if hasDebug}
			<Control position="top-right" class="text-right">
				<Debug {bounds} {level} {zoom} />
				<Button
					size="icon"
					variant={showRoutes ? 'default' : 'outline'}
					aria-label={t.routesOverlayTitle}
					aria-pressed={showRoutes}
					title={t.routesOverlayTitle}
					onclick={() => {
						showRoutes = !showRoutes;
					}}
				>
					<Waypoints class="w-5 h-5" />
				</Button>
			</Control>
		{/if}

		<LevelSelect {bounds} {zoom} bind:level />

		{#if browser}
			{#if isSmallScreen.current}
				<Drawer class="relative z-10 h-full mt-3 flex flex-col" bind:showMap>
					{@render resultContent()}
				</Drawer>
			{:else}
				<div class="maplibregl-ctrl-top-left flex flex-col max-h-[97vh]">
					{@render resultContent()}
				</div>
			{/if}
		{/if}

		<div class="maplibregl-ctrl-{isSmallScreen.current ? 'top-left' : 'bottom-right'}">
			<div class="maplibregl-ctrl maplibregl-ctrl-attrib">
				<div class="maplibregl-ctrl-attrib-inner">
					&copy; <a href="http://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a>
					{#if withHillshades}
						| <a href="https://mapterhorn.com/attribution" target="_blank">Mapterhorn</a>
					{/if}
					{#if dataAttributionLink}
						| <a href={dataAttributionLink} target="_blank">{t.timetableSources}</a>
					{/if}
				</div>
			</div>
		</div>

		{#if showMap}
			{#if activeTab != 'isochrones'}
				<Control position="top-right" class="w-fit float-right">
					{@const selectedColorMode = colorModeOptions.find((o) => o.value == colorMode)}
					<Select.Root type="single" bind:value={colorMode} items={colorModeOptions}>
						<Select.Trigger class="bg-background w-40 gap-2">
							{#if selectedColorMode}
								{@const Icon = selectedColorMode.icon}
								<Icon class="h-[1.2rem] w-[1.2rem]" />
								<span class="grow text-left">{selectedColorMode.label}</span>
							{/if}
						</Select.Trigger>
						<Select.Content align="end">
							{#each colorModeOptions as option (option.value)}
								{@const Icon = option.icon}
								<Select.Item value={option.value} label={option.label} class="gap-2">
									<Icon class="h-[1.2rem] w-[1.2rem]" />
									{option.label}
								</Select.Item>
							{/each}
						</Select.Content>
					</Select.Root>
				</Control>
				<Control position="top-right" class="w-fit float-right pb-4">
					<Button
						class={bearing === 0 ? 'hidden' : null}
						size="icon"
						title={t.resetToNorth}
						onclick={() => map!.resetNorth()}
					>
						<Compass class="w-5 h-5" />
					</Button>
					<Button size="icon" title={t.showMyLocation} onclick={() => getLocation()}>
						<LocateFixed class="w-5 h-5" />
					</Button>
					<Button
						size="icon"
						title={t.toggleHillshades}
						aria-pressed={withHillshades}
						variant={withHillshades ? 'default' : 'outline'}
						onclick={() => (withHillshades = !withHillshades)}
					>
						<MountainSnow class="w-5 h-5" />
					</Button>
				</Control>
				{#if showRoutes}
					<Routes
						{map}
						{bounds}
						{zoom}
						shapesDebugEnabled={serverConfig?.shapesDebugEnabled === true}
					/>
				{/if}
				<Rentals
					{map}
					{bounds}
					{zoom}
					{theme}
					isSmallScreen={isSmallScreen.current}
					debug={hasDebug}
				/>
			{/if}

			{#if colorMode === 'stops'}
				<StopsView {map} {bounds} {zoom} {level} {theme} />
			{/if}
			<RailViz
				{map}
				{bounds}
				{zoom}
				colorMode={colorMode === 'rt' || colorMode === 'route' || colorMode === 'mode'
					? colorMode
					: 'none'}
			/>
			<Isochrones
				{map}
				{isochronesData}
				streetModes={arriveBy ? preTransitModes : postTransitModes}
				wheelchair={pedestrianProfile === 'WHEELCHAIR'}
				maxAllTime={arriveBy ? maxPreTransitTime : maxPostTransitTime}
				{maxTravelTime}
				active={activeTab == 'isochrones'}
				options={isochronesOptions}
			/>

			<Popup trigger="contextmenu" children={contextMenu} />

			{#if from && activeTab == 'connections'}
				<Marker
					color="green"
					draggable={true}
					{level}
					bind:location={from}
					bind:marker={fromMarker}
				/>
			{/if}

			{#if stop && activeTab == 'departures'}
				<Marker
					color="black"
					draggable={false}
					{level}
					bind:location={stop}
					bind:marker={stopMarker}
				/>
			{/if}

			{#if to && activeTab == 'connections'}
				<Marker color="red" draggable={true} {level} bind:location={to} bind:marker={toMarker} />
			{/if}

			{#if via && activeTab == 'connections'}
				{#each via as v, i (`${i}-${v.match?.id}`)}
					{#if hasPosition(v)}
						<Marker color="#f59e0b" draggable={false} {level} location={v} title={v.label} />
					{/if}
				{/each}
			{/if}

			{#if one && activeTab == 'isochrones'}
				<Marker
					color="yellow"
					draggable={true}
					{level}
					bind:location={one}
					bind:marker={oneMarker}
				/>
			{/if}
		{/if}
	</Map>
{/if}
