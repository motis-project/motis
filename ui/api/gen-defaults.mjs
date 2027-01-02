import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { parse } from 'yaml';

const spec = parse(readFileSync('../../openapi.yaml', 'utf8'));

const exports = [];
const byPath = [];
for (const [path, methods] of Object.entries(spec.paths)) {
	for (const op of Object.values(methods)) {
		const defaults = Object.fromEntries(
			(op.parameters ?? [])
				.filter((p) => p.in === 'query' && p.schema?.default !== undefined)
				.map((p) => [p.name, p.schema.default])
		);
		if (op.operationId && Object.keys(defaults).length !== 0) {
			exports.push(
				`export const ${op.operationId}Defaults = ${JSON.stringify(defaults, null, '\t')};\n`
			);
			byPath.push(`\t'${path}': ${op.operationId}Defaults`);
		}
	}
}
exports.push(
	`export const defaultsByPath: Record<string, Record<string, unknown>> = {\n${byPath.join(',\n')}\n};\n`
);

writeFileSync('openapi/defaults.gen.ts', exports.join('\n'));
// Lets consumers get these types from this package instead of depending on @hey-api/client-fetch.
appendFileSync(
	'openapi/index.ts',
	"\nexport * from './defaults.gen';\nexport type { QuerySerializerOptions, RequestResult } from '@hey-api/client-fetch';\n"
);
