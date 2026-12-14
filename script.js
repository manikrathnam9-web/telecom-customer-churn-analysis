let currentResults = [];

function escapeHtml(value) {
  const div = document.createElement('div');
  div.textContent = value === null || value === undefined ? '' : String(value);
  return div.innerHTML;
}

function setStatusBanner(node, message, kind = '') {
  if (!node) return;
  node.textContent = message;
  node.className = kind ? `status-banner ${kind}` : 'status-banner';
}

function renderModelGraph(modelComparison, bestModel) {
  const bars = document.querySelector('.bars');
  if (!bars) return;
  bars.innerHTML = '';
  (modelComparison || []).forEach((model) => {
    const row = document.createElement('div');
    row.className = 'bar-row';
    const activeClass = model.name === bestModel ? ' active-bar' : '';
    row.innerHTML = `
      <span class="bar-label">${escapeHtml(model.name)}</span>
      <span class="bar-outer"><span class="bar-inner${activeClass}" style="width: ${Number(model.score)}%;"></span></span>
      <strong>${Number(model.score).toFixed(2)}%</strong>
    `;
    bars.appendChild(row);
  });
}

function renderExplainability(shapFactors, permutationFactors) {
  const shapList = document.getElementById('shap-list');
  const permList = document.getElementById('importance-list');

  if (shapList) {
    shapList.innerHTML = '';
    if (!shapFactors || !shapFactors.length) {
      const li = document.createElement('li');
      li.textContent = 'Run the pipeline to generate SHAP values.';
      shapList.appendChild(li);
    } else {
      shapFactors.forEach((item) => {
        const li = document.createElement('li');
        li.textContent = `${item.feature}: ${Number(item.importance).toFixed(4)}`;
        shapList.appendChild(li);
      });
    }
  }

  if (permList) {
    permList.innerHTML = '';
    if (!permutationFactors || !permutationFactors.length) {
      const li = document.createElement('li');
      li.textContent = 'Run the pipeline to generate permutation importance.';
      permList.appendChild(li);
    } else {
      permutationFactors.forEach((factor) => {
        const li = document.createElement('li');
        li.textContent = factor;
        permList.appendChild(li);
      });
    }
  }
}

function renderSegmentLeaderboard(leaderboard) {
  const tbody = document.getElementById('segment-leaderboard-body');
  if (!tbody) return;
  tbody.innerHTML = '';
  (leaderboard || []).forEach((row) => {
    const tr = document.createElement('tr');
    const revAtRisk = row.total_revenue_at_risk !== undefined ? Number(row.total_revenue_at_risk).toFixed(2) : '0.00';
    tr.innerHTML = `
      <td><strong>${escapeHtml(row.customer_segment)}</strong></td>
      <td>${Number(row.customers).toLocaleString()}</td>
      <td>${Number(row.avg_churn_risk).toFixed(1)}%</td>
      <td>$${Number(row.avg_monthly_bill).toFixed(2)}</td>
      <td>$${Number(revAtRisk).toLocaleString()}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderVisualizations(figures) {
  const grid = document.getElementById('visualization-grid');
  if (!grid) return;
  grid.innerHTML = '';
  (figures || []).forEach((figure) => {
    const card = document.createElement('div');
    card.className = 'viz-card';
    if (figure.available) {
      const img = document.createElement('img');
      img.src = figure.url;
      img.alt = figure.title;
      img.loading = 'lazy';
      const title = document.createElement('strong');
      title.textContent = figure.title;
      card.appendChild(img);
      card.appendChild(title);
    } else {
      card.innerHTML = `
        <strong>${escapeHtml(figure.title)}</strong>
        <p class="text-muted">Run the pipeline to generate this chart.</p>
      `;
    }
    grid.appendChild(card);
  });
}

function updateMetrics(metrics, bestModel) {
  const map = {
    'metric-accuracy': metrics.accuracy,
    'metric-precision': metrics.precision,
    'metric-recall': metrics.recall,
    'metric-f1': metrics.f1,
    'metric-roc-auc': metrics.roc_auc,
    'metric-pr-auc': metrics.pr_auc,
  };
  Object.entries(map).forEach(([id, val]) => {
    const node = document.getElementById(id);
    if (node && val !== undefined && val !== null) {
      node.textContent = `${Number(val).toFixed(2)}%`;
    }
  });

  const bestNode = document.getElementById('best-model-name');
  if (bestNode && bestModel) bestNode.textContent = bestModel;

  document.querySelectorAll('#model .chip').forEach((chip) => {
    chip.classList.toggle('active', chip.textContent === bestModel);
  });
}

function updateOverviewKpis(kpis) {
  if (!kpis) return;
  document.getElementById('kpi-total-customers').textContent = Number(kpis.total_customers || 0).toLocaleString();
  document.getElementById('kpi-churned-customers').textContent = Number(kpis.churned_customers || 0).toLocaleString();
  document.getElementById('kpi-churn-rate').textContent = `${Number(kpis.churn_rate || 0).toFixed(2)}%`;
  document.getElementById('kpi-at-risk').textContent = Number(kpis.at_risk_customers || 0).toLocaleString();
  document.getElementById('kpi-revenue-at-risk').textContent = `$${Number(kpis.revenue_at_risk || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

async function loadSqlAnalytics() {
  const container = document.getElementById('sql-analytics-grid');
  if (!container) return;
  try {
    const res = await fetch('/api/sql-analytics');
    if (!res.ok) return;
    const data = await res.json();
    container.innerHTML = '';
    (data.reports || []).forEach((rep) => {
      const card = document.createElement('div');
      card.className = 'feature-card';
      const noteHtml = rep.note ? `<p class="text-muted" style="font-size: 0.8rem; margin: 6px 0 0;">${escapeHtml(rep.note)}</p>` : '';
      card.innerHTML = `
        <strong>${escapeHtml(rep.title)}</strong>
        <p class="text-muted" style="margin: 6px 0;">Rows: ${Number(rep.row_count).toLocaleString()} | Columns: ${rep.columns.length}</p>
        <p style="font-size: 0.85rem; color: #cbd5e1; margin: 0;">${escapeHtml(rep.columns.slice(0, 6).join(', '))}${rep.columns.length > 6 ? '...' : ''}</p>
        ${noteHtml}
      `;
      container.appendChild(card);
    });
  } catch (err) {
    console.error('SQL analytics load error:', err);
  }
}

async function loadDashboard() {
  const badge = document.getElementById('api-health-badge');
  try {
    const [dashRes, healthRes] = await Promise.all([fetch('/api/dashboard'), fetch('/health')]);
    if (healthRes.ok && badge) {
      const h = await healthRes.json();
      badge.textContent = h.model_ready ? 'API Healthy · Model Ready' : 'API Degraded · No Model';
    }
    if (!dashRes.ok) throw new Error(`Dashboard request failed: ${dashRes.status}`);
    const payload = await dashRes.json();
    renderModelGraph(payload.model_comparison, payload.best_model);
    renderExplainability(payload.shap_factors, payload.importance_factors);
    renderSegmentLeaderboard(payload.segment_leaderboard);
    renderVisualizations(payload.figures);
    updateMetrics(payload.metrics || {}, payload.best_model);
    updateOverviewKpis(payload.portfolio_kpis);
  } catch (error) {
    console.error(error);
    if (badge) badge.textContent = 'API Unavailable';
  }
}

function renderFilteredTable() {
  const tbody = document.getElementById('dataset-table');
  if (!tbody) return;
  const searchVal = (document.getElementById('search-customer')?.value || '').trim().toLowerCase();
  const segVal = document.getElementById('filter-segment')?.value || 'ALL';
  const riskVal = document.getElementById('filter-risk')?.value || 'ALL';

  const filtered = currentResults.filter((row) => {
    const cid = String(row.customer_id ?? '').toLowerCase();
    const matchesSearch = !searchVal || cid.includes(searchVal);
    const matchesSeg = segVal === 'ALL' || row.segment === segVal;
    const matchesRisk = riskVal === 'ALL' || row.risk_category === riskVal;
    return matchesSearch && matchesSeg && matchesRisk;
  });

  tbody.innerHTML = '';
  if (!filtered.length) {
    const tr = document.createElement('tr');
    tr.innerHTML = '<td colspan="7" class="text-muted">No matching customers found.</td>';
    tbody.appendChild(tr);
    return;
  }

  filtered.slice(0, 100).forEach((row) => {
    const tr = document.createElement('tr');
    const predClass = row.prediction === 'Churn' ? 'pill-churn' : 'pill-stay';
    const riskClass = `pill-${String(row.risk_category || 'low').toLowerCase()}`;
    tr.innerHTML = `
      <td>${escapeHtml(row.customer_id)}</td>
      <td>${(Number(row.churn_probability) * 100).toFixed(1)}%</td>
      <td><span class="pill ${predClass}">${escapeHtml(row.prediction)}</span></td>
      <td><span class="pill ${riskClass}">${escapeHtml(row.risk_category)}</span></td>
      <td>${escapeHtml(row.segment)}</td>
      <td>$${Number(row.revenue_at_risk || 0).toFixed(2)}</td>
      <td>${escapeHtml(row.recommended_action)}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderDatasetResults(payload) {
  const datasetResults = document.getElementById('dataset-results');
  const explanationList = document.getElementById('explanation-list');
  const dashboard = document.getElementById('analysis-dashboard');
  const datasetSummary = document.getElementById('dataset-summary');

  currentResults = payload.results || [];
  const s = payload.summary || {};
  const revNote = s.revenue_data_available === false ? ' · (No revenue/charge columns in CSV)' : '';
  datasetSummary.textContent = `Analyzed ${s.total_customers} customers · ${s.churned_customers} predicted churn (${s.churn_rate}%) · $${Number(s.total_revenue_at_risk || 0).toLocaleString()} revenue at risk (threshold ${s.threshold_used})${revNote}.`;

  const loyal = s.segment_counts?.Loyal || 0;
  const atRisk = s.segment_counts?.['At Risk'] || 0;
  const dormant = s.segment_counts?.Dormant || 0;

  dashboard.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card"><span>Uploaded Customers</span><strong>${Number(s.total_customers || 0).toLocaleString()}</strong></div>
      <div class="kpi-card danger"><span>Predicted Churn</span><strong>${Number(s.churned_customers || 0).toLocaleString()} (${s.churn_rate}%)</strong></div>
      <div class="kpi-card warning"><span>At Risk / Dormant</span><strong>${atRisk} / ${dormant}</strong></div>
      <div class="kpi-card"><span>Loyal</span><strong>${loyal}</strong></div>
      <div class="kpi-card warning"><span>Revenue At Risk</span><strong>$${Number(s.total_revenue_at_risk || 0).toLocaleString()}</strong></div>
    </div>
  `;

  renderFilteredTable();

  explanationList.innerHTML = '';
  (payload.explanations || []).slice(0, 10).forEach((exp) => {
    const li = document.createElement('li');
    li.textContent = `${exp.customer_id}: ${(exp.top_drivers || []).join(', ')}`;
    explanationList.appendChild(li);
  });

  datasetResults.style.display = 'block';
}

function addInteractions() {
  const toggle = document.getElementById('toggle-features');
  if (toggle) {
    toggle.addEventListener('click', () => {
      const panels = document.getElementById('explainability-panels');
      const isHidden = panels.style.display === 'none';
      panels.style.display = isHidden ? 'grid' : 'none';
      toggle.textContent = isHidden ? 'Hide Details' : 'Show Details';
    });
  }

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel-content').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(btn.getAttribute('data-tab')).classList.add('active');
    });
  });

  [
    { id: 'form-account-length', valId: 'val-account-length' },
    { id: 'form-service-calls', valId: 'val-service-calls' },
    { id: 'form-day-minutes', valId: 'val-day-minutes' },
    { id: 'form-day-calls', valId: 'val-day-calls' },
  ].forEach(({ id, valId }) => {
    const input = document.getElementById(id);
    const display = document.getElementById(valId);
    if (input && display) {
      input.addEventListener('input', () => {
        display.textContent = input.value;
      });
    }
  });

  const fileUpload = document.getElementById('file-upload');
  const analyzeButton = document.getElementById('analyze-button');
  const csvText = document.getElementById('csv-text');
  const status = document.getElementById('upload-status');
  const loadSampleBtn = document.getElementById('load-sample-button');

  if (loadSampleBtn) {
    loadSampleBtn.addEventListener('click', async () => {
      setStatusBanner(status, 'Loading sample data...', 'loading');
      try {
        const res = await fetch('/api/sample');
        if (!res.ok) throw new Error('Failed to load sample data.');
        const data = await res.json();
        csvText.value = data.csv_text || '';
        if (fileUpload) fileUpload.value = '';
        setStatusBanner(status, 'Sample data loaded. Click "Run Churn Analysis".', 'success');
      } catch (err) {
        setStatusBanner(status, err.message || 'Error loading sample data.', 'error');
      }
    });
  }

  if (analyzeButton) {
    analyzeButton.addEventListener('click', async () => {
      const formData = new FormData();
      if (fileUpload?.files?.length) {
        formData.append('file', fileUpload.files[0]);
      } else if (csvText.value.trim()) {
        formData.append('csv_text', csvText.value.trim());
      } else {
        setStatusBanner(status, 'Please upload a .csv file or paste CSV data.', 'error');
        return;
      }

      analyzeButton.disabled = true;
      setStatusBanner(status, 'Analyzing dataset...', 'loading');
      try {
        const response = await fetch('/api/analyze', { method: 'POST', body: formData });
        if (!response.ok) {
          const errBody = await response.json().catch(() => ({ detail: response.statusText }));
          throw new Error(errBody.detail || `Server error: ${response.status}`);
        }
        const payload = await response.json();
        renderDatasetResults(payload);
        setStatusBanner(status, `Analyzed ${payload.summary.total_customers} customers successfully.`, 'success');
      } catch (err) {
        setStatusBanner(status, err.message || 'Analysis failed.', 'error');
      } finally {
        analyzeButton.disabled = false;
      }
    });
  }

  ['search-customer', 'filter-segment', 'filter-risk'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener('input', renderFilteredTable);
      el.addEventListener('change', renderFilteredTable);
    }
  });

  const singleForm = document.getElementById('single-predict-form');
  const predictSingleBtn = document.getElementById('predict-single-button');
  if (singleForm) {
    singleForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      predictSingleBtn.disabled = true;
      predictSingleBtn.textContent = 'Predicting...';
      const formData = new FormData();
      formData.append('customer_id', document.getElementById('form-customer-id').value);
      formData.append('state', document.getElementById('form-state').value);
      formData.append('account_length', document.getElementById('form-account-length').value);
      formData.append('international_plan', document.getElementById('form-intl-plan').value);
      formData.append('voice_mail_plan', document.getElementById('form-vmail-plan').value);
      formData.append('customer_service_calls', document.getElementById('form-service-calls').value);
      formData.append('total_day_minutes', document.getElementById('form-day-minutes').value);
      formData.append('total_day_calls', document.getElementById('form-day-calls').value);

      try {
        const response = await fetch('/api/predict_customer', { method: 'POST', body: formData });
        if (!response.ok) {
          const errData = await response.json().catch(() => ({ detail: response.statusText }));
          throw new Error(errData.detail || `Server error: ${response.status}`);
        }
        const result = await response.json();
        document.getElementById('res-customer-id').textContent = result.customer_id;
        const probPct = `${(result.churn_probability * 100).toFixed(1)}%`;
        document.getElementById('res-probability').textContent = probPct;
        const bar = document.getElementById('res-probability-bar');
        bar.style.width = probPct;
        bar.style.background = result.prediction === 'Churn' ? '#fb7185' : '#34d399';
        document.getElementById('res-status').textContent = result.prediction;
        document.getElementById('res-segment').textContent = `${result.segment} (${result.risk_category})`;
        document.getElementById('res-action').textContent = result.recommended_action;

        const driversList = document.getElementById('res-drivers-list');
        driversList.innerHTML = '';
        (result.top_drivers || []).forEach((d) => {
          const li = document.createElement('li');
          li.textContent = d;
          driversList.appendChild(li);
        });
        document.getElementById('single-result-panel').style.display = 'block';
      } catch (err) {
        alert(err.message || 'Prediction failed.');
      } finally {
        predictSingleBtn.disabled = false;
        predictSingleBtn.textContent = 'Predict Churn Status';
      }
    });
  }
}

window.addEventListener('DOMContentLoaded', () => {
  addInteractions();
  loadDashboard();
  loadSqlAnalytics();
});
