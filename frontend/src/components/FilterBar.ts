import { CPU_THREAD_LABELS, cpuThreadClass } from '../provenance';
import type { CpuThreadFilter } from '../provenance';
import type { BenchmarkData, MetricScope, Run } from '../schema';
import type { AppState, ChartViewMode } from '../state';
import {
  setSelectedMetricScope,
  setSelectedModel,
  setSelectedVariant,
  setSelectedPenalty,
  setSelectedSolver,
  toggleScaleKey,
  setBackend,
  toggleExternal,
  setChartViewMode,
} from '../state';
import { h } from '../utils/dom';
import {
  filterRuns,
  getMetricScopeLabel,
  getUniqueValues,
  getUniqueScaleKeys,
  getScaleLabelMap,
  runHasMetricScope,
} from '../data';

export function renderFilterBar(
  allRuns: Run[],
  data: BenchmarkData,
  state: AppState,
  onUpdate: () => void,
): HTMLElement {
  const bar = h('div', { class: 'filter-bar' });

  const viewControl = h('div', {
    class: 'chart-view-control',
    title:
      'Focused keeps charts readable by using one representative scale and Auto/best solver groups when possible. Full matrix shows every filtered chart group. The table is unchanged.',
  });
  viewControl.appendChild(h('span', { class: 'filter-label' }, 'Chart view:'));
  const viewButtons: Array<{ mode: ChartViewMode; label: string }> = [
    { mode: 'focused', label: 'Focused' },
    { mode: 'full', label: 'Full matrix' },
  ];
  for (const { mode, label } of viewButtons) {
    const active = state.chartViewMode === mode;
    const button = h(
      'button',
      {
        type: 'button',
        class: `view-toggle-btn${active ? ' active' : ''}`,
        'aria-pressed': String(active),
        'data-chart-view': mode,
      },
      label,
    );
    button.addEventListener('click', () => {
      setChartViewMode(state, mode);
      onUpdate();
    });
    viewControl.appendChild(button);
  }
  bar.appendChild(viewControl);

  // Metric scope is upstream of model/variant/penalty. It makes the inference
  // rows already in the canonical bundle directly discoverable and reserves a
  // stable frontend contract for forthcoming current CV sources.
  const scopeOptionState: AppState = {
    ...state,
    selectedMetricScope: 'all',
    selectedCpuThreads: 'all',
    selectedModelId: null,
    selectedVariant: null,
    selectedPenalty: null,
    selectedSolver: null,
    selectedScaleKeys: new Set(),
    selectedBackends: new Set(),
    showExternal: new Set(),
  };
  const scopeOptionRuns = filterRuns(allRuns, scopeOptionState, {
    ignoreExternal: true,
    ignoreMetricScope: true,
  });
  const scopeControl = h('div', {
    class: 'metric-scope-control',
    title: 'Filter by benchmark task. Zero-count scopes remain disabled until matching data is registered.',
  });
  scopeControl.appendChild(h('span', { class: 'filter-label' }, 'Metric scope:'));
  const scopes: MetricScope[] = [
    'all',
    'fit',
    'cross_validation',
    'inference',
    'prediction',
    'selection',
    'operation',
  ];
  for (const scope of scopes) {
    const count = scope === 'all'
      ? scopeOptionRuns.length
      : scopeOptionRuns.filter(run => runHasMetricScope(run, scope)).length;
    const active = state.selectedMetricScope === scope;
    const disabled = scope !== 'all' && count === 0;
    const shortLabel = scope === 'cross_validation' ? 'CV' : getMetricScopeLabel(scope);
    const button = h(
      'button',
      {
        type: 'button',
        class: `scope-toggle-btn${active ? ' active' : ''}`,
        'aria-pressed': String(active),
        'data-metric-scope': scope,
        title: disabled
          ? `No current ${getMetricScopeLabel(scope).toLowerCase()} rows in this category/environment.`
          : `${getMetricScopeLabel(scope)} benchmark rows: ${count}`,
      },
      `${shortLabel} (${count})`,
    ) as HTMLButtonElement;
    button.disabled = disabled;
    button.addEventListener('click', () => {
      if (disabled) return;
      setSelectedMetricScope(state, scope);
      onUpdate();
    });
    scopeControl.appendChild(button);
  }
  bar.appendChild(scopeControl);

  // Option runs: exclude self + downstream filters so selecting a value
  // doesn't shrink the dropdown to only that value (avoids stale-filter deadlock).
  const modelOptionState: AppState = {
    ...state,
    selectedCpuThreads: 'all',
    selectedModelId: null,
    selectedVariant: null,
    selectedPenalty: null,
    selectedSolver: null,
    selectedScaleKeys: new Set(),
    selectedBackends: new Set(),
    showExternal: new Set(),
  };
  const modelOptionRuns = filterRuns(allRuns, modelOptionState);

  const penaltyOptionState: AppState = {
    ...state,
    selectedPenalty: null,
    selectedSolver: null,
    selectedScaleKeys: new Set(),
  };
  const penaltyOptionRuns = filterRuns(allRuns, penaltyOptionState, { ignoreCpuThreads: true });

  const solverOptionState: AppState = {
    ...state,
    selectedSolver: null,
    selectedScaleKeys: new Set(),
  };
  const solverOptionRuns = filterRuns(allRuns, solverOptionState, { ignoreCpuThreads: true });

  // Include GPU host CPU limits; ignore this filter for its own option counts.
  const threadRuns = filterRuns(allRuns, state, { ignoreCpuThreads: true });
  const threadLabel = h('label', { class: 'cpu-thread-control', title: 'Reported host CPU thread limits, not measured utilization. GPU rows retain host CPU limits. Requested-only records are not observed.' }, 'Host CPU limits: ');
  const threadSelect = h('select', { 'aria-label': 'Host CPU thread limits' }) as HTMLSelectElement;
  for (const value of Object.keys(CPU_THREAD_LABELS) as CpuThreadFilter[]) {
    const count = value === 'all' ? threadRuns.length : threadRuns.filter(run => cpuThreadClass(run) === value).length;
    const option = h('option', { value }, `${CPU_THREAD_LABELS[value]} (${count})`) as HTMLOptionElement;
    option.selected = state.selectedCpuThreads === value;
    option.disabled = value !== 'all' && count === 0 && !option.selected;
    threadSelect.appendChild(option);
  }
  threadSelect.addEventListener('change', () => {
    state.selectedCpuThreads = threadSelect.value as CpuThreadFilter;
    onUpdate();
  });
  threadLabel.appendChild(threadSelect);
  bar.appendChild(threadLabel);

  // Model selector
  const modelIds = getUniqueValues(modelOptionRuns, 'model_id');
  if (modelIds.length > 0) {
    bar.appendChild(h('span', { class: 'filter-label' }, 'Model:'));
    const sel = h('select');
    sel.appendChild(h('option', { value: '' }, 'All'));
    for (const m of modelIds) {
      const opt = h('option', { value: m }, m);
      if (m === state.selectedModelId) opt.setAttribute('selected', '');
      sel.appendChild(opt);
    }
    sel.addEventListener('change', () => {
      setSelectedModel(state, (sel as HTMLSelectElement).value || null);
      onUpdate();
    });
    bar.appendChild(sel);
  }

  // Variant selector (appears after model selected, when variants exist)
  if (state.selectedModelId) {
    const variantRuns = filterRuns(allRuns, {
      ...state,
      selectedVariant: null,
      selectedPenalty: null,
      selectedSolver: null,
      selectedScaleKeys: new Set(),
    } as AppState, { ignoreCpuThreads: true });
    const variants = getUniqueValues(
      variantRuns.filter((r) => r.model_id === state.selectedModelId && r.variant),
      'variant',
    );
    if (variants.length > 0) {
      bar.appendChild(h('span', { class: 'filter-label' }, 'Variant:'));
      const vsel = h('select');
      vsel.appendChild(h('option', { value: '' }, 'All'));
      for (const v of variants) {
        const opt = h('option', { value: v }, v);
        if (v === state.selectedVariant) opt.setAttribute('selected', '');
        vsel.appendChild(opt);
      }
      vsel.addEventListener('change', () => {
        const val = (vsel as HTMLSelectElement).value;
        setSelectedVariant(state, val || null);
        onUpdate();
      });
      bar.appendChild(vsel);
    }
  }

  // Penalty selector. Canonical unpenalized rows may use penalty=null, while
  // null in UI state means "All"; avoid rendering an empty selector for those
  // models. Future mixed matrices should represent the baseline as "none".
  let modelPenalties: string[] = [];
  if (state.selectedModelId) {
    modelPenalties = getUniqueValues(
      penaltyOptionRuns.filter((r) => r.model_id === state.selectedModelId),
      'penalty',
    );
    if (modelPenalties.length > 0) {
      bar.appendChild(h('span', { class: 'filter-label' }, 'Penalty:'));
      const sel = h('select');
      sel.appendChild(h('option', { value: '' }, 'All'));
      for (const p of modelPenalties) {
        const opt = h('option', { value: p }, p || 'none');
        if (p === state.selectedPenalty) opt.setAttribute('selected', '');
        sel.appendChild(opt);
      }
      sel.addEventListener('change', () => {
        setSelectedPenalty(state, (sel as HTMLSelectElement).value || null);
        onUpdate();
      });
      bar.appendChild(sel);
    }
  }

  // Solver selection follows an explicit penalty when a penalty dimension is
  // present. For purely unpenalized models, expose solver directly after model/
  // variant so IRLS/Newton/etc. remain filterable.
  const canSelectSolver = Boolean(
    state.selectedModelId &&
    (state.selectedPenalty !== null || modelPenalties.length === 0),
  );
  if (canSelectSolver) {
    const solvers = getUniqueValues(
      solverOptionRuns.filter(
        (r) =>
          r.model_id === state.selectedModelId &&
          (state.selectedPenalty === null || r.penalty === state.selectedPenalty),
      ),
      'solver',
    );
    if (solvers.length > 0) {
      bar.appendChild(h('span', { class: 'filter-label' }, 'Solver:'));
      const sel = h('select');
      sel.appendChild(h('option', { value: '' }, 'All'));
      for (const s of solvers) {
        const opt = h('option', { value: s }, s);
        if (s === state.selectedSolver) opt.setAttribute('selected', '');
        sel.appendChild(opt);
      }
      sel.addEventListener('change', () => {
        setSelectedSolver(state, (sel as HTMLSelectElement).value || null);
        onUpdate();
      });
      bar.appendChild(sel);
    }
  }

  // Scale chips — derive from data filtered by everything EXCEPT scale and
  // downstream CPU thread limits (selecting a scale resets Host CPU limits).
  // Render every available scale: silently slicing the list makes valid
  // benchmark cases impossible to select in broad category views.
  const scaleOptionRuns = filterRuns(allRuns, state, { ignoreScale: true, ignoreCpuThreads: true });
  const scaleKeys = getUniqueScaleKeys(scaleOptionRuns);
  if (scaleKeys.length > 0) {
    bar.appendChild(h('span', { class: 'filter-label' }, 'Scale:'));
    const labelMap = getScaleLabelMap(data.runs);
    for (const sk of scaleKeys) {
      const active = state.selectedScaleKeys.has(sk);
      const chip = h(
        'span',
        {
          class: `scale-chip${active ? ' active' : ''}`,
          'data-scale-key': sk,
          'aria-pressed': String(active),
        },
        labelMap.get(sk) ?? sk,
      );
      chip.addEventListener('click', () => {
        toggleScaleKey(state, sk);
        onUpdate();
      });
      bar.appendChild(chip);
    }
  }

  // Backend radio
  bar.appendChild(h('span', { class: 'filter-divider' }, 'Backend:'));
  for (const bk of ['all', 'numpy', 'cupy', 'torch']) {
    const label = bk === 'all' ? 'All' : bk;
    const radio = h('label', { class: 'filter-option' });
    const inp = h('input', {
      type: 'radio',
      name: 'backend',
      value: bk,
    }) as HTMLInputElement;
    if (bk === 'all' && state.selectedBackends.size === 0) inp.checked = true;
    if (bk !== 'all' && state.selectedBackends.has(bk)) inp.checked = true;
    inp.addEventListener('change', () => {
      setBackend(
        state,
        bk === 'all' ? null : (bk as 'numpy' | 'cupy' | 'torch'),
      );
      onUpdate();
    });
    radio.appendChild(inp);
    radio.appendChild(document.createTextNode(label));
    bar.appendChild(radio);
  }

  // External frameworks (context-aware: only those with runs in current filter
  // context, ignoring downstream CPU thread limits so active checkboxes stay
  // visible and toggleable across CPU thread filter changes).
  const extAvailableRuns = filterRuns(allRuns, state, { ignoreExternal: true, ignoreCpuThreads: true });
  const extAvailable = new Set(
    extAvailableRuns.filter((r) => r.framework !== 'statgpu').map((r) => r.framework),
  );
  const extFrameworks = data.frameworks.filter(
    (f) => f.external && extAvailable.has(f.framework_id),
  );
  if (extFrameworks.length > 0) {
    bar.appendChild(h('span', { class: 'filter-divider' }, 'External:'));
  }
  for (const fw of extFrameworks) {
    const ext = fw.framework_id;
    const lbl = h('label', { class: 'filter-option' });
    const cb = h('input', {
      type: 'checkbox',
      value: ext,
    }) as HTMLInputElement;
    if (state.showExternal.has(ext)) cb.checked = true;
    cb.addEventListener('change', () => {
      toggleExternal(state, ext);
      onUpdate();
    });
    lbl.appendChild(cb);
    lbl.appendChild(document.createTextNode(fw.display_name));
    bar.appendChild(lbl);
  }

  return bar;
}
