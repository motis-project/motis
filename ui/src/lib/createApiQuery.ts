import { browser } from '$app/environment';
import {
	createInfiniteQuery,
	createQuery,
	keepPreviousData,
	type InfiniteData,
	type QueryKey
} from '@tanstack/svelte-query';

export class ApiError extends Error {
	constructor(
		readonly serverMessage: string | undefined,
		readonly status: number | undefined
	) {
		super(serverMessage);
	}
}

type ApiCall<Q, T> = (options: { query: Q; signal: AbortSignal }) => Promise<{
	data?: T;
	error?: { error?: string };
	response?: Response;
}>;

type Options<Q, T, R> = {
	debounceMs?: number;
	map: (data: T, query: Q) => R;
};

const defaults = {
	retry: false,
	staleTime: 60_000,
	networkMode: 'always',
	refetchOnWindowFocus: false,
	refetchOnReconnect: false
} as const;

const createFetcher = <Q, T, R>(call: ApiCall<Q, T>, options: Options<Q, T, R>) => {
	let lastStart = -Infinity;
	return async (query: Q, signal: AbortSignal) => {
		if (options.debounceMs) {
			const isBurst = Date.now() - lastStart < options.debounceMs;
			lastStart = Date.now();
			if (isBurst) {
				await new Promise((resolve) => setTimeout(resolve, options.debounceMs));
				signal.throwIfAborted();
			}
		}
		const { data, error, response } = await call({ query, signal });
		if (error) {
			throw new ApiError(error.error, response?.status);
		}
		return options.map(data!, query);
	};
};

export const createApiQuery = <Q, T, R>(
	name: string,
	call: ApiCall<Q, T>,
	getQuery: () => Q | undefined,
	options: Options<Q, T, R>
) => {
	const fetcher = createFetcher(call, options);
	return createQuery<R>(() => {
		const query = getQuery();
		return {
			...defaults,
			queryKey: [name, query],
			enabled: browser && query !== undefined,
			placeholderData: keepPreviousData,
			queryFn: ({ signal }) => fetcher(query!, signal)
		};
	});
};

export const createPagedApiQuery = <
	Q extends { pageCursor?: string },
	T,
	R extends { previousPageCursor: string; nextPageCursor: string }
>(
	name: string,
	call: ApiCall<Q, T>,
	getQuery: () => Q | undefined,
	options: Options<Q, T, R>
) => {
	const fetcher = createFetcher(call, options);
	return createInfiniteQuery<R, Error, InfiniteData<R>, QueryKey, string | undefined>(() => {
		const query = getQuery();
		return {
			...defaults,
			queryKey: [name, query],
			enabled: browser && query !== undefined,
			initialPageParam: undefined,
			getPreviousPageParam: (page) => page.previousPageCursor || undefined,
			getNextPageParam: (page) => page.nextPageCursor || undefined,
			queryFn: ({ pageParam, signal }) => fetcher({ ...query!, pageCursor: pageParam }, signal)
		};
	});
};
