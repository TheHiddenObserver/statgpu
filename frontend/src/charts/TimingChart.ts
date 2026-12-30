import { echarts, type ECharts } from '../echarts';
import { timingValue, timingScopeLabel } from '../timing';
import type { Run } from '../schema';
import type { AppState } from '../state';
import { CHART_STYLE, COLORS } from '../utils/theme';
import { formatModelName } from '../utils/format';
import { chartGroupIdentity, chartSolverFamilyIdentity } from '../identity';

interface TimingSelection {
  runs: Run[];
  notes: string[];
  penaltyScope: 'penalized-only' | 'all';
  implementationScope: 'default-only' | 'all';
}

function groupKey(run: Run): string {
  return JSON.stringify([...chartGroupIdentity(run, Boolean(run.metrics.operation_timing)),
    run.metrics.operation_timing?.scope ?? null, run.metrics.operation_timing?.statistic ?? null]);
}

function solverFamilyKey(run: Run): string {
  return JSON.stringify(chartSolverFamilyIdentity(run, false));
}

function shouldFocusPenalizedRows(state: AppState): boolean {
  return (
    state.selectedCategoryIds.size === 1 &&
    state.selectedCategoryIds.has('penalized_glm') &&
    state.selectedPenalty === null
  );
}

function shouldFocusDefaultSurvivalImplementation(state: AppState): boolean {
  return (
    state.selectedCategoryIds.size === 1 &&
    state.selectedCategoryIds.has('survival')
  );
}

export function selectTimingRuns(runs: Run[], state: AppState): TimingSelection {
  const timingRuns = runs.filter((run) => timingValue(run) !== null);
  if (state.chartViewMode === 'full' || timingRuns.length === 0) {
    return {
      runs: timingRuns,
      notes: ['Full matrix'],
      penaltyScope: 'all',
      implementationScope: 'all',
    };
  }

  let focused = timingRuns;
  const notes = ['Focused'];
  let penaltyScope: TimingSelection['penaltyScope'] = 'all';
  let implementationScope: TimingSelection['implementationScope'] = 'all';

  // Penalized GLM has a dedicated category, while unpenalized GLM is available
  // in the separate GLM category. Keep the default focused view on true
  // penalty comparisons without changing the table or the actual filter state. An explicit
  // penalty selection always takes precedence, and Full matrix retains all rows.
  if (shouldFocusPenalizedRows(state)) {
    const penalizedRows = focused.filter(
      (run) => Boolean(run.penalty) && run.penalty !== 'none',
    );
    if (penalizedRows.length > 0) {
      focused = penalizedRows;
      penaltyScope = 'penalized-only';
      notes.push('penalized rows only');
    }
  }

  // CoxPH's cpu_numba result is a separate implementation run, not a separate
  // backend. In the compact Survival view, keep the canonical NumPy CPU series
  // and omit the additional Numba implementation so the chart does not imply
  // two distinct CPU backends. Full matrix and the table preserve the raw row.
  if (shouldFocusDefaultSurvivalImplementation(state)) {
    const defaultRows = focused.filter(
      (run) => !(
        run.framework === 'statgpu' &&
        run.backend === 'numpy' &&
        run.implementation === 'numba'
      ),
    );
    if (defaultRows.length > 0 && defaultRows.length < focused.length) {
      focused = defaultRows;
      implementationScope = 'default-only';
      notes.push('default NumPy implementation');
    }
  }

  // When the user has not explicitly selected scales, use the largest workload
  // represented in the current filter context. This keeps the default chart
  // legible without changing the table or the actual filter state.
  if (state.selectedScaleKeys.size === 0) {
    const scales = new Map<string, Run['scale']>();
    for (const run of focused) scales.set(run.scale.scale_key, run.scale);
    const representative = [...scales.values()].sort((a, b) => {
      const workloadDiff = b.n_samples * b.n_features - a.n_samples * a.n_features;
      if (workloadDiff !== 0) return workloadDiff;
      if (b.n_samples !== a.n_samples) return b.n_samples - a.n_samples;
      return b.n_features - a.n_features;
    })[0];
    if (representative) {
      focused = focused.filter(
        (run) => run.scale.scale_key === representative.scale_key,
      );
      notes.push(representative.label);
    }
  } else {
    notes.push('selected scale filter');
  }

  // Prefer dispatch/Auto(best) groups where they exist. Match by canonical
  // chart-group identity so any external reference rows in the same group stay
  // visible. Domains without dispatch rows retain their complete focused view.
  const dispatchRuns = focused.filter(
    (run) =>
      run.framework === 'statgpu' &&
      (run.solver_kind === 'dispatch' || run.solver === 'auto'),
  );
  const dispatchGroupKeys = new Set(dispatchRuns.map(groupKey));
  const familiesWithDispatch = new Set(dispatchRuns.map(solverFamilyKey));
  if (familiesWithDispatch.size > 0) {
    const before = focused.length;
    focused = focused.filter(
      (run) =>
        !familiesWithDispatch.has(solverFamilyKey(run)) ||
        dispatchGroupKeys.has(groupKey(run)),
    );
    if (focused.length < before) notes.push('Auto/best solver groups');
  }

  return { runs: focused, notes, penaltyScope, implementationScope };
}

export function formatGroupLabel(run: Run, focused: boolean, includeScale = false): string {
  const variant = run.variant ? ` (${run.variant})` : '';
  const operation = run.metrics.operation_timing;
  const detail = operation ? ` · ${timingScopeLabel(run)} · ${operation.statistic}` : '';
  const model = `${formatModelName(run.model_id)}${variant}${detail}`;
  const penalty = run.penalty && run.penalty !== 'none' ? run.penalty : null;
  const solver = run.solver_display ?? run.solver ?? 'unknown';
  const provenance = `Session: ${run.benchmark_session_id ?? run.env_id} · Source: ${run.source.file}`;

  if (focused) {
    const solverPart = run.solver === 'auto' || run.solver_kind === 'dispatch'
      ? null
      : solver;
    return [model, penalty, solverPart, includeScale ? run.scale.label : null, provenance]
      .filter(Boolean)
      .join(' · ');
  }

  const firstLine = [model, penalty].filter(Boolean).join(' · ');
  return `${firstLine}\n${solver} · ${run.scale.label}\n${provenance}`;
}

/** Escape every data-derived text fragment at the HTML tooltip boundary. */
function escapeTooltipText(value: string): string {
  return value.replace(/[&<>"']/g, (character) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[character]!);
}

type TimingTooltipItem = {
  seriesName: string;
  value: number | null;
  color: string;
  axisValueLabel?: string;
  dataIndex?: number;
};

export function formatTimingTooltip(params: TimingTooltipItem[], categories?: string[]): string {
  // Resolve the complete category when available rather than a possibly shortened axis label.
  const first = params[0];
  const label = categories && first?.dataIndex !== undefined
    ? categories[first.dataIndex]
    : first?.axisValueLabel;
  const heading = label
    ? `<b>${escapeTooltipText(label.replace(/\n/g, ' · '))}</b><br/>`
    : '';
  const values = params
    .filter((param) => typeof param.value === 'number' && Number.isFinite(param.value))
    .map((param) => {
      // ECharts supplies palette hex colors. Unknown color forms get a fixed
      // marker instead of entering an HTML attribute or CSS declaration.
      const color = /^#[0-9a-f]{3}(?:[0-9a-f]{3})?$/i.test(param.color)
        ? param.color : '#fff';
      return `<span style="color:${color}">●</span> ${escapeTooltipText(param.seriesName)}: <b>${param.value!.toFixed(2)} ms</b>`;
    }).join('<br/>');
  return `${heading}${values || 'No data'}`;
}

export function renderTimingChart(
  el: HTMLElement,
  runs: Run[],
  state: AppState,
  chartInstances: ECharts[],
): void {
  let chart = echarts.getInstanceByDom(el);
  if (!chart) {
    chart = echarts.init(el);
    chartInstances.push(chart);
  }

  const selection = selectTimingRuns(runs, state);
  const timingRuns = selection.runs;
  const timingTitle = timingRuns.some(run => run.metrics.operation_timing) ? 'Operation Time' : 'Fit Time';
  el.dataset.chartView = state.chartViewMode;
  el.dataset.penaltyScope = selection.penaltyScope;
  el.dataset.implementationScope = selection.implementationScope;
  el.setAttribute(
    'aria-label',
    `${timingTitle} chart — ${state.chartViewMode === 'focused' ? 'focused representative view' : 'full matrix view'}${selection.penaltyScope === 'penalized-only' ? '; penalized rows only' : ''}${selection.implementationScope === 'default-only' ? '; default NumPy implementation only' : ''}`,
  );

  if (timingRuns.length === 0) {
    el.dataset.timingGroups = '0';
    el.dataset.timingDisplayed = '0';
    chart.clear();
    chart.setOption({
      title: {
        text: 'No timing data',
        left: 'center',
        top: 'center',
        textStyle: { color: CHART_STYLE.muted, fontSize: 14 },
      },
    });
    return;
  }

  interface TimingSeries {
    key: string;
    label: string;
    backend: string | null;
    framework: string;
    impl: string | null;
  }
  function makeSeries(run: Run): TimingSeries {
    const impl = run.implementation ?? null;
    const identity = [run.framework, run.backend ?? null, impl];
    return {
      key: JSON.stringify(identity),
      label:
        run.framework === 'statgpu'
          ? [run.backend, impl].filter(Boolean).join('/') || (run.backend ?? 'statgpu')
          : run.framework,
      backend: run.backend,
      framework: run.framework,
      impl,
    };
  }

  type GroupKey = string;
  const groups = new Map<GroupKey, { label: string; bySeries: Map<string, number> }>();
  const seriesMeta = new Map<string, TimingSeries>();
  const isFocused = state.chartViewMode === 'focused';
  const includeScaleInFocusedLabel = isFocused && state.selectedScaleKeys.size > 1;

  for (const run of timingRuns) {
    const key = groupKey(run);
    if (!groups.has(key)) {
      groups.set(key, {
        label: formatGroupLabel(run, isFocused, includeScaleInFocusedLabel),
        bySeries: new Map(),
      });
    }
    const series = makeSeries(run);
    seriesMeta.set(series.key, series);
    groups.get(key)!.bySeries.set(series.key, timingValue(run)!);
  }

  const allGroups = [...groups.entries()].sort(([, a], [, b]) =>
    a.label.localeCompare(b.label),
  );
  const sortedGroups = isFocused ? allGroups.slice(0, 14) : allGroups;
  const categories = sortedGroups.map(([, group]) => group.label);
  const hasScroll = !isFocused && sortedGroups.length > 30;
  el.dataset.timingGroups = String(allGroups.length);
  el.dataset.timingDisplayed = String(sortedGroups.length);

  const subtitleParts = [...selection.notes];
  if (timingRuns.some(run => run.evidence && !run.evidence.performance_eligible)) {
    subtitleParts.push('diagnostic timings, not performance-qualified');
  }
  if (isFocused && allGroups.length > sortedGroups.length) {
    subtitleParts.push(`showing ${sortedGroups.length}/${allGroups.length} groups`);
  } else if (hasScroll) {
    subtitleParts.push(`scroll to browse all ${sortedGroups.length} groups`);
  }

  const allKeys = new Set<string>();
  for (const [, group] of sortedGroups) {
    for (const seriesKey of group.bySeries.keys()) allKeys.add(seriesKey);
  }
  const preferredLabels = ['numpy', 'numpy/numba', 'cupy', 'torch', ...state.showExternal];
  const seriesOrder: TimingSeries[] = [];
  for (const label of preferredLabels) {
    for (const [key, series] of seriesMeta) {
      if (series.label === label && allKeys.has(key)) seriesOrder.push(series);
    }
  }
  for (const [key, series] of seriesMeta) {
    if (allKeys.has(key) && !seriesOrder.some((item) => item.key === key)) {
      seriesOrder.push(series);
    }
  }

  const series = seriesOrder.map((item) => ({
    name: item.label,
    type: 'bar' as const,
    barMaxWidth: 22,
    data: sortedGroups.map(([, group]) => group.bySeries.get(item.key) ?? null),
    itemStyle: {
      color: COLORS[item.label] || COLORS[item.backend || ''] || '#8a93a3',
      borderRadius: [3, 3, 0, 0],
    },
  }));

  const dataZoom = hasScroll
    ? [
        {
          type: 'inside' as const,
          xAxisIndex: 0,
          startValue: 0,
          endValue: Math.min(29, sortedGroups.length - 1),
        },
        {
          type: 'slider' as const,
          xAxisIndex: 0,
          bottom: 30,
          height: 12,
          startValue: 0,
          endValue: Math.min(29, sortedGroups.length - 1),
          showDetail: false,
          brushSelect: false,
        },
      ]
    : [];

  chart.setOption(
    {
      title: {
        text: `${timingTitle} (ms)`,
        subtext: subtitleParts.join(' · '),
        left: 'center',
        textStyle: { fontSize: 13, color: CHART_STYLE.text },
        subtextStyle: { fontSize: 10, color: CHART_STYLE.muted },
      },
      tooltip: {
        trigger: 'axis',
        confine: true,
        extraCssText: 'max-width: calc(100% - 24px); white-space: normal; overflow-wrap: anywhere;',
        backgroundColor: CHART_STYLE.tooltipBackground,
        borderWidth: 0,
        textStyle: { color: '#fff' },
        formatter: (params: TimingTooltipItem[]) =>
          `<div class="timing-tooltip">${formatTimingTooltip(params, categories)}</div>`,
      },
      legend: {
        bottom: 2,
        textStyle: { fontSize: 11, color: CHART_STYLE.text },
        itemWidth: 18,
        itemHeight: 9,
      },
      grid: {
        left: 12,
        right: 12,
        top: 64,
        bottom: hasScroll ? 82 : 62,
        containLabel: true,
      },
      xAxis: {
        type: 'category',
        data: categories,
        axisLine: { lineStyle: { color: CHART_STYLE.axis } },
        axisTick: { alignWithLabel: true, lineStyle: { color: CHART_STYLE.axis } },
        axisLabel: {
          fontSize: 10,
          color: CHART_STYLE.text,
          rotate: isFocused ? 30 : 38,
          width: 118,
          overflow: 'truncate',
          hideOverlap: true,
        },
      },
      yAxis: {
        type: 'log',
        name: 'ms',
        nameTextStyle: { color: CHART_STYLE.muted },
        axisLine: { show: false },
        axisLabel: { fontSize: 10, color: CHART_STYLE.text },
        splitLine: { lineStyle: { color: CHART_STYLE.grid } },
      },
      dataZoom,
      series,
    },
    true,
  );
}
