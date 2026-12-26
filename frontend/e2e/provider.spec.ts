import { test, expect } from '@playwright/test';
import type { ParseReport, SourceInventory } from '../src/schema';
import { groupPhysicalEnvironments, StaticJsonBenchmarkProvider } from '../src/providers/benchmark';

function validBenchmarkData() {
  return {
    schema_version: '1.1.0',
    generated: '2026-09-05T00:00:00Z',
    meta: {
      generator: 'provider-contract-test',
      git_sha: '0'.repeat(40),
      generation_id: '1'.repeat(64),
    },
    environments: [
      {
        env_id: 'test-env',
        label: 'Test environment',
        gpu: 'none',
        cpu: 'test-cpu',
      },
    ],
    categories: [],
    models: [],
    frameworks: [],
    comparisons: [],
    runs: [],
  };
}

test.describe('Benchmark data provider contract', () => {
  test('fails closed for an unsupported benchmark schema', async ({ page }) => {
    await page.route('**/data/benchmark_data.json', async route => {
      const response = await route.fetch();
      const body = await response.json();
      body.schema_version = '99.0.0';
      await route.fulfill({ response, json: body });
    });

    await page.goto('/');
    await expect(page.getByText(/Unsupported schema 99\.0\.0; expected 1\.1\.0 or 1\.2\.0/)).toBeVisible();
    await expect(page.locator('.header')).toHaveCount(0);
  });

  test('keeps valid data when optional metadata has another generation', async ({ page }) => {
    await page.route('**/data/parse_report.json', async route => {
      const response = await route.fetch();
      const body = await response.json();
      body.generation_id = '0'.repeat(64);
      await route.fulfill({ response, json: body });
    });

    await page.goto('/');
    await expect(page.locator('.header:not(.header-loading)')).toBeVisible({
      timeout: 60_000,
    });
    await expect(page.locator('.header-meta')).toHaveCount(1);
    await expect(page.locator('#timing-chart')).toBeVisible();
    await expect(page.locator('#env-select option')).toHaveCount(1);
    await expect(page.locator('#env-select')).toHaveValue('remote-p100');
    await expect(page.locator('#env-select option')).toContainText(
      '8 benchmark sessions',
    );
  });

  test('retries a required bundle after a transient failed load', async () => {
    let benchmarkAttempts = 0;
    const fetcher: typeof fetch = async input => {
      const url = String(input);
      if (url.endsWith('/data/benchmark_data.json')) {
        benchmarkAttempts += 1;
        if (benchmarkAttempts === 1) {
          return new Response('temporary failure', { status: 503 });
        }
        return Response.json(validBenchmarkData());
      }
      return new Response('', { status: 404 });
    };

    const provider = new StaticJsonBenchmarkProvider({
      baseUrl: 'https://example.invalid/dashboard/',
      fetcher,
    });

    let firstError: unknown = null;
    try {
      await provider.loadBundle();
    } catch (error) {
      firstError = error;
    }
    expect(String(firstError)).toContain(
      'Failed to load data/benchmark_data.json: 503',
    );

    const recovered = await provider.loadBundle();
    expect(recovered.data.schema_version).toBe('1.1.0');
    expect(recovered.data.environments[0].env_id).toBe('test-env');
    expect(benchmarkAttempts).toBe(2);

    // A successful bundle remains cached; only the rejected request is evicted.
    await provider.loadBundle();
    expect(benchmarkAttempts).toBe(2);
  });

  test('ignores malformed optional metadata instead of rejecting valid data', async () => {
    const fetcher: typeof fetch = async input => {
      const url = String(input);
      if (url.endsWith('/data/benchmark_data.json')) {
        return Response.json(validBenchmarkData());
      }
      if (
        url.endsWith('/data/parse_report.json') ||
        url.endsWith('/data/source_inventory.json')
      ) {
        return new Response('{not valid json', {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      return new Response('', { status: 404 });
    };

    const provider = new StaticJsonBenchmarkProvider({
      baseUrl: 'https://example.invalid/dashboard/',
      fetcher,
    });
    const bundle = await provider.loadBundle();

    expect(bundle.data.schema_version).toBe('1.1.0');
    expect(bundle.parseReport).toBeNull();
    expect(bundle.sourceInventory).toBeNull();
  });
});


test('hardware grouping is explicit and preserves source environment objects', () => {
  const environments = [
    { env_id: 'session-a', label: 'Session A', gpu: 'P100', cpu: 'CPU', physical_env_id: 'p100' },
    { env_id: 'session-b', label: 'Session B', gpu: 'P100', cpu: 'CPU', physical_env_id: 'p100' },
    { env_id: 'independent', label: 'Independent', gpu: 'P100', cpu: 'CPU' },
  ];
  const before = JSON.stringify(environments);
  const grouped = groupPhysicalEnvironments(environments);
  expect(grouped).toHaveLength(2);
  expect(grouped[0].env_id).toBe('p100');
  expect(grouped[0].member_env_ids).toEqual(['session-a', 'session-b']);
  expect(grouped[1].member_env_ids).toEqual(['independent']);
  expect(JSON.stringify(environments)).toBe(before);
});

test('rejects an incompatible schema and discards another generation of metadata', async () => {
  let schema = '99.0.0';
  const otherGen = '0'.repeat(64);
  const fetcher: typeof fetch = async input => {
    const url = String(input);
    if (url.endsWith('/data/benchmark_data.json')) {
      return Response.json({ ...validBenchmarkData(), schema_version: schema });
    }
    if (url.endsWith('/data/parse_report.json')) {
      return Response.json(validParseReport(otherGen));
    }
    if (url.endsWith('/data/source_inventory.json')) {
      return Response.json(validSourceInventory(otherGen));
    }
    return new Response('', { status: 404 });
  };
  const provider = new StaticJsonBenchmarkProvider({ baseUrl: './', fetcher });
  await expect(provider.loadBundle()).rejects.toThrow('Unsupported schema 99.0.0; expected 1.1.0 or 1.2.0');
  schema = '1.1.0';
  const recovered = await provider.loadBundle();
  expect(recovered.data.schema_version).toBe('1.1.0');
  expect(recovered.parseReport).toBeNull();
  expect(recovered.sourceInventory).toBeNull();
  provider.clearCache();
  schema = '1.2.0';
  const v12 = await provider.loadBundle();
  expect(v12.data.schema_version).toBe('1.2.0');
});

function validParseReport(generationId: string): ParseReport {
  return {
    report_version: '2.0',
    generation_id: generationId,
    files_seen: 12,
    files_parsed: 12,
    files_skipped: 0,
    runs_generated: 42,
    issues: [],
  };
}

function validSourceInventory(generationId: string): SourceInventory {
  return {
    inventory_version: '2.0',
    catalog_version: '1.0',
    catalog_digest: '2'.repeat(64),
    catalog_policy_digest: '3'.repeat(64),
    coverage_matrix_version: '1.0',
    coverage_matrix_digest: '4'.repeat(64),
    generation_id: generationId,
    discovered_json_artifacts: 20,
    classified_candidate_sources: 12,
    eligible_sources: 12,
    registered_sources: 12,
    available_registered_sources: 12,
    parsed_registered_sources: 12,
    eligible_unregistered_sources: 0,
    not_canonical_ready_sources: 0,
    historical_or_excluded_sources: 8,
    superseded_or_duplicate_sources: 0,
    unrelated_json_artifacts: 0,
    unclassified_artifacts: 0,
    catalog_entries: [],
    coverage_status_counts: { covered: 12 },
  };
}

test('accepts valid matching parse_report and source_inventory metadata', async () => {
  const data = validBenchmarkData();
  const report = validParseReport(data.meta.generation_id);
  const inventory = validSourceInventory(data.meta.generation_id);
  const fetcher: typeof fetch = async input => {
    const url = String(input);
    if (url.endsWith('/data/benchmark_data.json')) return Response.json(data);
    if (url.endsWith('/data/parse_report.json')) return Response.json(report);
    if (url.endsWith('/data/source_inventory.json')) return Response.json(inventory);
    return new Response('', { status: 404 });
  };
  const provider = new StaticJsonBenchmarkProvider({ baseUrl: './', fetcher });
  const bundle = await provider.loadBundle();
  expect(bundle.data.schema_version).toBe('1.1.0');
  expect(bundle.parseReport).toEqual(report);
  expect(bundle.sourceInventory).toEqual(inventory);
});

test('discards a parse report with invalid issues or invalid count fields individually', async () => {
  const data = validBenchmarkData();
  const genId = data.meta.generation_id;
  const malformedReports: Record<string, unknown>[] = [
    { ...validParseReport(genId), issues: 'not-an-array' },
    (() => {
      const copy: Record<string, unknown> = { ...validParseReport(genId) };
      delete copy.issues;
      return copy;
    })(),
    { ...validParseReport(genId), runs_generated: -1 },
    { ...validParseReport(genId), files_seen: 1.5 },
    (() => {
      const copy: Record<string, unknown> = { ...validParseReport(genId) };
      delete copy.files_parsed;
      return copy;
    })(),
  ];

  for (const badReport of malformedReports) {
    const fetcher: typeof fetch = async input => {
      const url = String(input);
      if (url.endsWith('/data/benchmark_data.json')) return Response.json(data);
      if (url.endsWith('/data/parse_report.json')) return Response.json(badReport);
      return new Response('', { status: 404 });
    };
    const provider = new StaticJsonBenchmarkProvider({ baseUrl: './', fetcher });
    const bundle = await provider.loadBundle();
    expect(bundle.data.schema_version).toBe('1.1.0');
    expect(bundle.parseReport).toBeNull();
  }
});

test('rejects malformed benchmark_data payloads including arrays, missing registries, and invalid environments', async () => {
  const malformedPayloads: Array<[unknown, RegExp]> = [
    [[], /Benchmark data is not a JSON object/],
    [{ ...validBenchmarkData(), categories: null }, /missing the categories array/],
    [{ ...validBenchmarkData(), environments: [] }, /at least one environment/],
    [{ ...validBenchmarkData(), environments: [null] }, /invalid environment entry/],
    [{ ...validBenchmarkData(), environments: [{ env_id: '   ', label: 'A', gpu: 'G', cpu: 'C' }] }, /invalid environment entry/],
    [{ ...validBenchmarkData(), environments: [{ env_id: 'a', label: 'A', gpu: 'G', cpu: 'C', physical_env_id: '' }] }, /invalid environment entry/],
    [{ ...validBenchmarkData(), environments: [{ env_id: 'a', label: 'A', gpu: 'G', cpu: 'C', physical_env_id: 123 }] }, /invalid environment entry/],
  ];
  for (const [payload, pattern] of malformedPayloads) {
    const fetcher: typeof fetch = async input => {
      if (String(input).endsWith('/data/benchmark_data.json')) {
        return Response.json(payload);
      }
      return new Response('', { status: 404 });
    };
    const provider = new StaticJsonBenchmarkProvider({ baseUrl: './', fetcher });
    await expect(provider.loadBundle()).rejects.toThrow(pattern);
  }
});

test('AbortSignal loads bypass shared cache and rethrow aborts without poisoning cached loads', async () => {
  let benchmarkAttempts = 0;
  const controller = new AbortController();
  controller.abort(new DOMException('cancelled', 'AbortError'));
  const fetcher: typeof fetch = async (input, init) => {
    if (init?.signal?.aborted) throw init.signal.reason;
    if (String(input).endsWith('/data/benchmark_data.json')) {
      benchmarkAttempts += 1;
      return Response.json(validBenchmarkData());
    }
    return new Response('', { status: 404 });
  };
  const provider = new StaticJsonBenchmarkProvider({ baseUrl: './', fetcher });
  await expect(provider.loadBundle({ signal: controller.signal })).rejects.toThrow(/cancelled/);
  const cached = await provider.loadBundle();
  expect(cached.data.schema_version).toBe('1.1.0');
  expect(benchmarkAttempts).toBe(1);
  // A non-aborted signaled load still bypasses the shared cache.
  const freshController = new AbortController();
  const uncached = await provider.loadBundle({ signal: freshController.signal });
  expect(uncached.data.schema_version).toBe('1.1.0');
  expect(benchmarkAttempts).toBe(2);
});

test('clearCache while an earlier load is in flight does not evict a newer cached request', async () => {
  let releaseFirst!: () => void;
  const firstGate = new Promise<void>(resolve => { releaseFirst = resolve; });
  let attempts = 0;
  const fetcher: typeof fetch = async input => {
    if (!String(input).endsWith('/data/benchmark_data.json')) {
      return new Response('', { status: 404 });
    }
    attempts += 1;
    if (attempts === 1) {
      await firstGate;
      return new Response('stale failure', { status: 503 });
    }
    return Response.json(validBenchmarkData());
  };
  const provider = new StaticJsonBenchmarkProvider({ baseUrl: './', fetcher });
  const first = provider.loadBundle();
  provider.clearCache();
  const second = await provider.loadBundle();
  expect(second.data.schema_version).toBe('1.1.0');
  releaseFirst();
  await expect(first).rejects.toThrow('Failed to load data/benchmark_data.json: 503');
  // The newer successful promise must remain cached after the stale failure rejects.
  await provider.loadBundle();
  expect(attempts).toBe(2);
});

test('discards a source inventory with invalid metadata fields individually', async () => {
  const data = validBenchmarkData();
  const genId = data.meta.generation_id;
  const malformedInventories: Record<string, unknown>[] = [
    (() => {
      const copy: Record<string, unknown> = { ...validSourceInventory(genId) };
      delete copy.parsed_registered_sources;
      return copy;
    })(),
    { ...validSourceInventory(genId), parsed_registered_sources: -1 },
    { ...validSourceInventory(genId), discovered_json_artifacts: 1.5 },
    (() => {
      const copy: Record<string, unknown> = { ...validSourceInventory(genId) };
      delete copy.catalog_version;
      return copy;
    })(),
    (() => {
      const copy: Record<string, unknown> = { ...validSourceInventory(genId) };
      delete copy.catalog_entries;
      return copy;
    })(),
    { ...validSourceInventory(genId), catalog_entries: 'not-an-array' },
    (() => {
      const copy: Record<string, unknown> = { ...validSourceInventory(genId) };
      delete copy.coverage_status_counts;
      return copy;
    })(),
    { ...validSourceInventory(genId), coverage_status_counts: [] },
    { ...validSourceInventory(genId), coverage_status_counts: { covered: -1 } },
    { ...validSourceInventory(genId), catalog_digest: 123 },
    { ...validSourceInventory(genId), superseded_or_duplicate_sources: -1 },
  ];

  for (const badInventory of malformedInventories) {
    const fetcher: typeof fetch = async input => {
      const url = String(input);
      if (url.endsWith('/data/benchmark_data.json')) return Response.json(data);
      if (url.endsWith('/data/source_inventory.json')) return Response.json(badInventory);
      return new Response('', { status: 404 });
    };
    const provider = new StaticJsonBenchmarkProvider({ baseUrl: './', fetcher });
    const bundle = await provider.loadBundle();
    expect(bundle.data.schema_version).toBe('1.1.0');
    expect(bundle.sourceInventory).toBeNull();
  }
});
