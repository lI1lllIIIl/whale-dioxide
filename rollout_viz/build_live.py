"""Generate the live page from the same template as standalone reports."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = r"""
<script>
let selectedRun = new URLSearchParams(location.search).get('id');
let selectedExperiment = new URLSearchParams(location.search).get('experiment') || selectedRun?.split('/')[0];
let followLatest = !selectedRun && !selectedExperiment;
let compareId = null;
let shownVersion = '';
let refreshing = false, pending = false, selectionEpoch = 0, activeController = null;
document.querySelector('#follow-latest').checked = followLatest;

function replaceOptions(select, rows, selected) {
  const changed = select.options.length !== rows.length || rows.some(([value, label], i) =>
    select.options[i]?.value !== value || select.options[i]?.textContent !== label);
  if (changed) select.replaceChildren(...rows.map(([value, label]) => {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = label;
    return option;
  }));
  select.value = selected || '';
}

function renderChoices(data) {
  const experiments = data.experiments || [];
  const entries = data.runs || [];
  const experimentSelect = document.querySelector('#experiment-select');
  experimentSelect.style.display = '';
  replaceOptions(experimentSelect, experiments.map(entry =>
    [entry.id, `${entry.status} · ${entry.kind} · ${entry.id}`]), selectedExperiment);
  const runSelect = document.querySelector('#run-select');
  runSelect.style.display = '';
  document.querySelector('#follow-wrap').style.display = '';
  replaceOptions(runSelect, entries.map(entry =>
    [entry.id, `${entry.kind === 'preparing' ? '准备中' : entry.kind === 'events' ? '世界' : '片段'} · ${entry.label.split('/').slice(-3).join('/')}`]),
    selectedRun);
  const compareSelect = document.querySelector('#compare-select');
  const experiment = experiments.find(entry => entry.id === selectedExperiment);
  compareSelect.style.display = experiment?.kind === 'evaluation' ? '' : 'none';
  replaceOptions(compareSelect, [['', '对比另一评测…'],
    ...experiments.filter(entry => entry.kind === 'evaluation' && entry.id !== selectedExperiment)
      .map(entry => [entry.id, `${entry.status} · ${entry.id}`])], compareId);
}

async function refreshLive() {
  if (window.rolloutImportActive) return;
  if (refreshing) { pending = true; return; }
  refreshing = true;
  const epoch = selectionEpoch;
  const controller = new AbortController();
  activeController = controller;
  try {
    const params = new URLSearchParams({experiment:selectedExperiment || '', id:selectedRun || '',
      version:shownVersion, follow:followLatest ? '1' : '0', compare:compareId || ''});
    const response = await fetch('/api/live?' + params, {cache:'no-store', signal:controller.signal});
    if (!response.ok) throw new Error('实时数据 HTTP ' + response.status);
    const data = await response.json();
    if (epoch !== selectionEpoch) { pending = true; return; }
    if (!data.changed) return;
    selectedExperiment = data.experiment_id || null;
    selectedRun = data.item_id || null;
    renderChoices(data);
    const overview = data.overview;
    const report = data.report || {source:selectedExperiment || 'live', kind:'preparing',
      run_status:overview?.status, run_error:overview?.error,
      turns:[], summary:{}, event_counts:{}, orphan_game_results:[]};
    report.overview = overview;
    if (data.comparison) report.comparison = data.comparison;
    setRolloutReport(report);
    shownVersion = data.version;
  } catch (error) {
    if (error.name !== 'AbortError') document.querySelector('#source').textContent = '实时连接失败：' + error.message;
  } finally {
    refreshing = false;
    activeController = null;
    if (pending) { pending = false; queueMicrotask(refreshLive); }
  }
}

function selectionChanged() {
  selectionEpoch++;
  shownVersion = '';
  document.querySelector('#source').textContent = '正在切换…';
  if (activeController) activeController.abort();
  refreshLive();
}

document.querySelector('#experiment-select').onchange = event => {
  window.rolloutImportActive = false;
  followLatest = false;
  document.querySelector('#follow-latest').checked = false;
  selectedExperiment = event.target.value;
  selectedRun = null; compareId = null;
  history.replaceState(null, '', '?experiment=' + encodeURIComponent(selectedExperiment));
  selectionChanged();
};
document.querySelector('#run-select').onchange = event => {
  window.rolloutImportActive = false;
  followLatest = false;
  document.querySelector('#follow-latest').checked = false;
  selectedRun = event.target.value;
  selectedExperiment = selectedRun.split('/')[0];
  history.replaceState(null, '', '?id=' + encodeURIComponent(selectedRun));
  selectionChanged();
};
document.querySelector('#compare-select').onchange = event => {
  compareId = event.target.value || null;
  selectionChanged();
};
document.querySelector('#follow-latest').onchange = event => {
  followLatest = event.target.checked;
  if (followLatest) {
    selectedExperiment = null;
    selectedRun = null;
    history.replaceState(null, '', location.pathname);
    selectionChanged();
  }
};
refreshLive();
setInterval(refreshLive, 3000);
</script>
"""


def main() -> None:
    template = (ROOT / "viewer.html").read_text(encoding="utf-8")
    empty = '{"source":"live","kind":"preparing","status":"连接中","turns":[],"summary":{},"event_counts":{},"orphan_game_results":[]}'
    page = template.replace("__ROLLOUT_DATA__", empty).replace("</body>", SCRIPT + "\n</body>")
    (ROOT / "live.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
