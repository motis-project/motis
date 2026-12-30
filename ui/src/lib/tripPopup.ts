import { getDelayColor, rgbToHex } from './Color';
import { formatTime } from './toDateTime';
import type { MetaData } from './types';

const createTime = (
	trip: MetaData,
	time: string,
	scheduledTime: string,
	delay: number
): (Node | string)[] => {
	if (!trip.realtime) {
		return [formatTime(new Date(time), trip.tz)];
	}

	const actual = document.createElement('span');
	actual.style.color = rgbToHex(getDelayColor(delay, true));
	actual.textContent = formatTime(new Date(time), trip.tz);

	const scheduled = document.createElement('span');
	scheduled.classList.toggle('line-through', delay != 0);
	scheduled.textContent = formatTime(new Date(scheduledTime), trip.tz);

	return [actual, ' ', scheduled];
};

export const createTripPopupContent = (trip: MetaData): DocumentFragment => {
	const name = document.createElement('strong');
	name.textContent = trip.displayName ?? '';

	const content = document.createDocumentFragment();
	content.append(
		name,
		document.createElement('br'),
		...createTime(trip, trip.departure, trip.scheduledDeparture, trip.departureDelay),
		` ${trip.from}`,
		document.createElement('br'),
		...createTime(trip, trip.arrival, trip.scheduledArrival, trip.arrivalDelay),
		` ${trip.to}`
	);
	return content;
};
