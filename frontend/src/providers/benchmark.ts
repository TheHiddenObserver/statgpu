import type {
  BenchmarkData,
  Environment,
  ParseReport,
  SourceInventory,
} from '../schema';

export const SUPPORTED_SCHEMA_VERSIONS = ['1.1.0', '1.2.0'] as const;
export const PARSE_REPORT_VERSION = '2.0';
export const SOURCE_INVENTORY_VERSION = '2.0';

export interface BenchmarkBundle {
  data: BenchmarkData;
  parseReport: ParseReport | null;
  sourceInventory: SourceInventory | null;
}

export interface BenchmarkLoadOptions {
  signal?: AbortSignal;
}

/**
 * Stable dashboard boundary. A future API-backed provider must return the same
 * normalized bundle and preserve the schema/version and generation-id checks.
 */
export interface BenchmarkDataProvider {
  loadBundle(options?: BenchmarkLoadOptions): Promise<BenchmarkBundle>;
  clearCache(): void;
}

export interface StaticJsonBenchmarkProviderOptions {
  baseUrl: string;
  fetcher?: typeof fetch;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export function groupPhysicalEnvironments(
  environments: Environment[],
): Environment[] {
  const groups = new Map<string, Environment[]>();
  for (const env of environments) {
    const physicalId = env.physical_env_id ?? env.env_id;
    const members = groups.get(physicalId) ?? [];
    members.push(env);
    groups.set(physicalId, members);
  }

  return [...groups.entries()].map(([physicalId, members]) => {
    const representative =
      members.find(env => env.env_id === physicalId) ?? members[0];
    const sessionSuffix =
      members.length > 1 ? ' · ' + members.length + ' benchmark sessions' : '';
    return {
      ...representative,
      env_id: physicalId,
      physical_env_id: physicalId,
      member_env_ids: members.map(env => env.env_id),
      label: representative.label + sessionSuffix,
    };
  });
}

function validateBenchmarkData(value: unknown): BenchmarkData {
  const record = asRecord(value);
  if (!record) throw new Error('Benchmark data is not a JSON object');
  if (
    typeof record.schema_version !== 'string' ||
    !(SUPPORTED_SCHEMA_VERSIONS as readonly string[]).includes(record.schema_version)
  ) {
    throw new Error(
      `Unsupported schema ${String(record.schema_version)}; expected ${SUPPORTED_SCHEMA_VERSIONS.join(' or ')}`,
    );
  }
  if (typeof record.generated !== 'string') {
    throw new Error('Benchmark data is missing generated timestamp');
  }
  const meta = asRecord(record.meta);
  if (
    !meta ||
    typeof meta.generator !== 'string' ||
    typeof meta.git_sha !== 'string' ||
    typeof meta.generation_id !== 'string'
  ) {
    throw new Error('Benchmark data is missing required meta fields');
  }
  for (const field of ['environments', 'categories', 'models', 'frameworks', 'comparisons', 'runs'] as const) {
    if (!Array.isArray(record[field])) {
      throw new Error(`Benchmark data is missing the ${field} array`);
    }
  }
  const environments = record.environments as unknown[];
  if (environments.length === 0) {
    throw new Error('Benchmark data must contain at least one environment');
  }
  for (const env of environments) {
    const envRecord = asRecord(env);
    if (
      !envRecord ||
      typeof envRecord.env_id !== 'string' ||
      envRecord.env_id.trim().length === 0 ||
      typeof envRecord.label !== 'string' ||
      typeof envRecord.gpu !== 'string' ||
      typeof envRecord.cpu !== 'string' ||
      (envRecord.physical_env_id !== undefined &&
        (typeof envRecord.physical_env_id !== 'string' ||
          envRecord.physical_env_id.trim().length === 0))
    ) {
      throw new Error('Benchmark data contains an invalid environment entry');
    }
  }
  const data = value as BenchmarkData;
  return {
    ...data,
    environments: groupPhysicalEnvironments(data.environments),
  };
}

function validateParseReport(value: unknown): ParseReport | null {
  const record = asRecord(value);
  if (
    !record ||
    record.report_version !== PARSE_REPORT_VERSION ||
    typeof record.generation_id !== 'string' ||
    !Array.isArray(record.issues)
  ) {
    return null;
  }
  const requiredCounts = [
    'files_seen',
    'files_parsed',
    'files_skipped',
    'runs_generated',
  ];
  if (
    requiredCounts.some(
      key => !Number.isInteger(record[key]) || Number(record[key]) < 0,
    )
  ) {
    return null;
  }
  return value as ParseReport;
}

function validateSourceInventory(value: unknown): SourceInventory | null {
  const record = asRecord(value);
  if (
    !record ||
    record.inventory_version !== SOURCE_INVENTORY_VERSION ||
    typeof record.generation_id !== 'string' ||
    typeof record.catalog_version !== 'string' ||
    !Array.isArray(record.catalog_entries)
  ) {
    return null;
  }
  const coverageCounts = asRecord(record.coverage_status_counts);
  if (
    !coverageCounts ||
    Object.values(coverageCounts).some(
      count => !Number.isInteger(count) || Number(count) < 0,
    )
  ) {
    return null;
  }
  const requiredCounts = [
    'discovered_json_artifacts',
    'classified_candidate_sources',
    'eligible_sources',
    'registered_sources',
    'available_registered_sources',
    'parsed_registered_sources',
    'eligible_unregistered_sources',
    'not_canonical_ready_sources',
    'historical_or_excluded_sources',
    'unclassified_artifacts',
  ];
  if (
    requiredCounts.some(
      key => !Number.isInteger(record[key]) || Number(record[key]) < 0,
    )
  ) {
    return null;
  }
  const optionalStrings = [
    'catalog_digest',
    'catalog_policy_digest',
    'coverage_matrix_version',
    'coverage_matrix_digest',
  ];
  if (
    optionalStrings.some(
      key => record[key] !== undefined && typeof record[key] !== 'string',
    )
  ) {
    return null;
  }
  const optionalCounts = [
    'superseded_or_duplicate_sources',
    'unrelated_json_artifacts',
  ];
  if (
    optionalCounts.some(
      key =>
        record[key] !== undefined &&
        (!Number.isInteger(record[key]) || Number(record[key]) < 0),
    )
  ) {
    return null;
  }
  return value as SourceInventory;
}

export class StaticJsonBenchmarkProvider implements BenchmarkDataProvider {
  private readonly baseUrl: string;
  private readonly fetcher: typeof fetch;
  private cachedBundle: Promise<BenchmarkBundle> | null = null;

  constructor(options: StaticJsonBenchmarkProviderOptions) {
    this.baseUrl = options.baseUrl.endsWith('/')
      ? options.baseUrl
      : `${options.baseUrl}/`;
    this.fetcher = options.fetcher ?? globalThis.fetch.bind(globalThis);
  }

  loadBundle(options: BenchmarkLoadOptions = {}): Promise<BenchmarkBundle> {
    // An AbortSignal is request-scoped and must not poison the shared cache.
    if (options.signal) return this.loadUncached(options.signal);
    if (!this.cachedBundle) {
      let request: Promise<BenchmarkBundle>;
      request = this.loadUncached().catch(error => {
        // Cache only successful bundles. A transient required-data failure must
        // not turn every later load in this page lifecycle into the same
        // permanently rejected Promise. Avoid clearing a newer request if
        // clearCache() was called while this one was still in flight.
        if (this.cachedBundle === request) this.cachedBundle = null;
        throw error;
      });
      this.cachedBundle = request;
    }
    return this.cachedBundle;
  }

  clearCache(): void {
    this.cachedBundle = null;
  }

  private async requiredJson(path: string, signal?: AbortSignal): Promise<unknown> {
    const response = await this.fetcher(`${this.baseUrl}${path}`, { signal });
    if (!response.ok) {
      throw new Error(`Failed to load ${path}: ${response.status}`);
    }
    return response.json();
  }

  private async optionalJson(path: string, signal?: AbortSignal): Promise<unknown | null> {
    try {
      const response = await this.fetcher(`${this.baseUrl}${path}`, { signal });
      if (!response.ok) return null;
      // Await inside the try so malformed optional JSON is treated the same as
      // an unavailable optional resource instead of rejecting the whole bundle.
      return await response.json();
    } catch (error) {
      if (signal?.aborted) throw error;
      return null;
    }
  }

  private async loadUncached(signal?: AbortSignal): Promise<BenchmarkBundle> {
    const [dataValue, reportValue, inventoryValue] = await Promise.all([
      this.requiredJson('data/benchmark_data.json', signal),
      this.optionalJson('data/parse_report.json', signal),
      this.optionalJson('data/source_inventory.json', signal),
    ]);
    const data = validateBenchmarkData(dataValue);
    let parseReport = validateParseReport(reportValue);
    let sourceInventory = validateSourceInventory(inventoryValue);
    if (parseReport?.generation_id !== data.meta.generation_id) parseReport = null;
    if (sourceInventory?.generation_id !== data.meta.generation_id) {
      sourceInventory = null;
    }
    return { data, parseReport, sourceInventory };
  }
}
