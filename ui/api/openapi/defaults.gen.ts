export const planDefaults = {
	"viaMinimumStay": [
		0,
		0
	],
	"maxTransfers": 14,
	"minTransferTime": 0,
	"additionalTransferTime": 0,
	"transferTimeFactor": 1,
	"maxMatchingDistance": 250,
	"pedestrianProfile": "FOOT",
	"cyclingSpeed": 4.2,
	"vehicleHeight": 4,
	"vehicleWidth": 2.55,
	"vehicleLength": 18.75,
	"vehicleWeight": 40,
	"vehicleHazmat": false,
	"vehicleHazmatWater": false,
	"vehicleAxleCount": 5,
	"vehicleAxleLoad": 11.5,
	"vehicleTrailer": true,
	"vehicleTopSpeed": 80,
	"vehicleLezAccess": true,
	"elevationCosts": "NONE",
	"useRoutedTransfers": false,
	"detailedLegs": true,
	"joinInterlinedLegs": true,
	"transitModes": [
		"TRANSIT"
	],
	"directModes": [
		"WALK"
	],
	"preTransitModes": [
		"WALK"
	],
	"postTransitModes": [
		"WALK"
	],
	"directRentalFormFactors": [],
	"preTransitRentalFormFactors": [],
	"postTransitRentalFormFactors": [],
	"directRentalPropulsionTypes": [],
	"preTransitRentalPropulsionTypes": [],
	"postTransitRentalPropulsionTypes": [],
	"directRentalProviders": [],
	"directRentalProviderGroups": [],
	"preTransitRentalProviders": [],
	"preTransitRentalProviderGroups": [],
	"postTransitRentalProviders": [],
	"postTransitRentalProviderGroups": [],
	"ignoreDirectRentalReturnConstraints": false,
	"ignorePreTransitRentalReturnConstraints": false,
	"ignorePostTransitRentalReturnConstraints": false,
	"numItineraries": 5,
	"timetableView": true,
	"arriveBy": false,
	"searchWindow": 900,
	"requireBikeTransport": false,
	"requireCarTransport": false,
	"noCompulsoryReservation": false,
	"maxPreTransitTime": 900,
	"maxPostTransitTime": 900,
	"maxDirectTime": 1800,
	"fastestDirectFactor": 10,
	"directFilter": true,
	"passengers": 1,
	"luggage": 0,
	"slowDirect": false,
	"fastestSlowDirectFactor": 3,
	"withFares": false,
	"numLegAlternatives": 0,
	"withScheduledSkippedStops": false,
	"realtimeMode": "REALTIME",
	"minimizeNonTransit": false,
	"minimizeModeSwitches": false,
	"avoidModes": []
};

export const oneToManyDefaults = {
	"vehicleHeight": 4,
	"vehicleWidth": 2.55,
	"vehicleLength": 18.75,
	"vehicleWeight": 40,
	"vehicleHazmat": false,
	"vehicleHazmatWater": false,
	"vehicleAxleCount": 5,
	"vehicleAxleLoad": 11.5,
	"vehicleTrailer": true,
	"vehicleTopSpeed": 80,
	"vehicleLezAccess": true,
	"elevationCosts": "NONE",
	"withDistance": false
};

export const oneToManyIntermodalDefaults = {
	"maxMatchingDistance": 250,
	"arriveBy": false,
	"maxTransfers": 14,
	"minTransferTime": 0,
	"additionalTransferTime": 0,
	"transferTimeFactor": 1,
	"useRoutedTransfers": false,
	"pedestrianProfile": "FOOT",
	"cyclingSpeed": 4.2,
	"vehicleHeight": 4,
	"vehicleWidth": 2.55,
	"vehicleLength": 18.75,
	"vehicleWeight": 40,
	"vehicleHazmat": false,
	"vehicleHazmatWater": false,
	"vehicleAxleCount": 5,
	"vehicleAxleLoad": 11.5,
	"vehicleTrailer": true,
	"vehicleTopSpeed": 80,
	"vehicleLezAccess": true,
	"elevationCosts": "NONE",
	"transitModes": [
		"TRANSIT"
	],
	"preTransitModes": [
		"WALK"
	],
	"postTransitModes": [
		"WALK"
	],
	"directMode": "WALK",
	"maxPreTransitTime": 900,
	"maxPostTransitTime": 900,
	"maxDirectTime": 1800,
	"withDistance": false,
	"requireBikeTransport": false,
	"requireCarTransport": false,
	"noCompulsoryReservation": false
};

export const oneToAllDefaults = {
	"maxTravelTime": 90,
	"arriveBy": false,
	"maxTransfers": 14,
	"minTransferTime": 0,
	"additionalTransferTime": 0,
	"transferTimeFactor": 1,
	"maxMatchingDistance": 250,
	"useRoutedTransfers": false,
	"pedestrianProfile": "FOOT",
	"cyclingSpeed": 4.2,
	"vehicleHeight": 4,
	"vehicleWidth": 2.55,
	"vehicleLength": 18.75,
	"vehicleWeight": 40,
	"vehicleHazmat": false,
	"vehicleHazmatWater": false,
	"vehicleAxleCount": 5,
	"vehicleAxleLoad": 11.5,
	"vehicleTrailer": true,
	"vehicleTopSpeed": 80,
	"vehicleLezAccess": true,
	"elevationCosts": "NONE",
	"transitModes": [
		"TRANSIT"
	],
	"preTransitModes": [
		"WALK"
	],
	"postTransitModes": [
		"WALK"
	],
	"requireBikeTransport": false,
	"requireCarTransport": false,
	"noCompulsoryReservation": false,
	"maxPreTransitTime": 900,
	"maxPostTransitTime": 900,
	"realtimeMode": "REALTIME"
};

export const geocodeDefaults = {
	"placeBias": 1
};

export const tripDefaults = {
	"withScheduledSkippedStops": false,
	"detailedLegs": true,
	"joinInterlinedLegs": true
};

export const refreshItineraryDefaults = {
	"requireDisplayNameMatch": true,
	"joinInterlinedLegs": true,
	"detailedLegs": true,
	"withFares": false,
	"withScheduledSkippedStops": false,
	"numLegAlternatives": 0,
	"transitModes": [
		"TRANSIT"
	],
	"preTransitModes": [
		"WALK"
	],
	"postTransitModes": [
		"WALK"
	],
	"pedestrianProfile": "FOOT",
	"useRoutedTransfers": false,
	"requireBikeTransport": false,
	"requireCarTransport": false,
	"noCompulsoryReservation": false,
	"cyclingSpeed": 4.2,
	"elevationCosts": "NONE",
	"maxMatchingDistance": 250,
	"maxPreTransitTime": 900,
	"maxPostTransitTime": 900,
	"preTransitRentalFormFactors": [],
	"postTransitRentalFormFactors": [],
	"preTransitRentalPropulsionTypes": [],
	"postTransitRentalPropulsionTypes": [],
	"preTransitRentalProviders": [],
	"postTransitRentalProviders": [],
	"preTransitRentalProviderGroups": [],
	"postTransitRentalProviderGroups": [],
	"ignorePreTransitRentalReturnConstraints": false,
	"ignorePostTransitRentalReturnConstraints": false
};

export const stoptimesDefaults = {
	"arriveBy": false,
	"both": false,
	"mode": [
		"TRANSIT"
	],
	"exactRadius": false,
	"withScheduledSkippedStops": false,
	"realtimeMode": "REALTIME",
	"withAlerts": true
};

export const tripsDefaults = {
	"precision": 5
};

export const stopInfoDefaults = {
	"exactRadius": false
};

export const rentalsDefaults = {
	"withProviders": true,
	"withStations": true,
	"withVehicles": true,
	"withZones": true
};

export const defaultsByPath: Record<string, Record<string, unknown>> = {
	'/api/v6/plan': planDefaults,
	'/api/v1/one-to-many': oneToManyDefaults,
	'/api/experimental/one-to-many-intermodal': oneToManyIntermodalDefaults,
	'/api/v6/one-to-all': oneToAllDefaults,
	'/api/v1/geocode': geocodeDefaults,
	'/api/v6/trip': tripDefaults,
	'/api/v6/refresh-itinerary': refreshItineraryDefaults,
	'/api/v6/stoptimes': stoptimesDefaults,
	'/api/v6/map/trips': tripsDefaults,
	'/api/v6/stop': stopInfoDefaults,
	'/api/v1/rentals': rentalsDefaults
};
