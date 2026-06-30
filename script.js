const segments = [
  { name: 'Loyal', meaning: 'Low churn risk, suitable for upselling and loyalty programs' },
  { name: 'At Risk', meaning: 'High probability of churning, needs retention offers' },
  { name: 'Dormant', meaning: 'Low engagement, requires win-back campaigns' },
];

const sqlReports = [
  'Total call duration',
  'Recharge frequency',
  'Complaint analysis',
  'Customer usage aggregation',
];

function renderSegmentTable() {
  const tbody = document.getElementById('segment-table');
  segments.forEach((segment) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${segment.name}</td>
      <td>${segment.meaning}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderModelGraph(modelComparison, bestModel) {
  const bars = document.querySelector('.bars');
  bars.innerHTML = '';
  modelComparison.forEach((model) => {
    const row = document.createElement('div');
    row.className = 'bar-row';
    const activeClass = model.name === bestModel ? ' active-bar' : '';
    row.innerHTML = `
      <span class="bar-label">${model.name}</span>
      <span class="bar-outer"><span class="bar-inner${activeClass}" style="width: ${model.score}%;"></span></span>
      <strong>${model.score.toFixed(1)}%</strong>
    `;
    bars.appendChild(row);
  });
}

function renderImportanceList(factors) {
  const list = document.getElementById('importance-list');
  list.innerHTML = '';
  if (!factors.length) {
    const li = document.createElement('li');
    li.textContent = 'Run the pipeline to generate feature importance reports.';
    list.appendChild(li);
    return;
  }
  factors.forEach((factor) => {
    const li = document.createElement('li');
    li.textContent = factor;
    list.appendChild(li);
  });
}

function renderSqlReports() {
  const list = document.getElementById('sql-report-list');
  sqlReports.forEach((report) => {
    const li = document.createElement('li');
    li.textContent = report;
    list.appendChild(li);
  });
}

function renderVisualizations(figures) {
  const grid = document.getElementById('visualization-grid');
  grid.innerHTML = '';
  figures.forEach((figure) => {
    const card = document.createElement('div');
    card.className = 'viz-card';
    if (figure.available) {
      card.innerHTML = `
        <img src="${figure.url}" alt="${figure.title}" loading="lazy" />
        <strong>${figure.title}</strong>
      `;
    } else {
      card.innerHTML = `
        <strong>${figure.title}</strong>
        <p class="text-muted">Run the pipeline to generate this chart.</p>
      `;
    }
    grid.appendChild(card);
  });
}

function updateMetrics(metrics, bestModel) {
  const metricCards = document.querySelectorAll('#metrics .metric-card strong');
  const values = [
    metrics.accuracy,
    metrics.precision,
    metrics.recall,
    metrics.f1,
    metrics.roc_auc,
  ];
  metricCards.forEach((node, index) => {
    if (values[index] !== undefined) {
      node.textContent = `${values[index].toFixed(2)}%`;
    }
  });

  const bestModelNode = document.querySelector('#model .feature-card .large');
  if (bestModelNode && bestModel) {
    bestModelNode.textContent = bestModel;
  }

  document.querySelectorAll('#model .chip').forEach((chip) => {
    chip.classList.toggle('active', chip.textContent === bestModel);
  });
}

function updateSegmentCounts(segmentCounts) {
  if (!segmentCounts || !Object.keys(segmentCounts).length) {
    return;
  }
  const summary = document.getElementById('segment-summary');
  if (!summary) {
    return;
  }
  summary.innerHTML = `
    <p><strong>Loyal:</strong> ${segmentCounts.Loyal || 0}</p>
    <p><strong>At Risk:</strong> ${segmentCounts['At Risk'] || 0}</p>
    <p><strong>Dormant:</strong> ${segmentCounts.Dormant || 0}</p>
  `;
}

async function loadDashboard() {
  try {
    const response = await fetch('/api/dashboard');
    if (!response.ok) {
      throw new Error(`Dashboard request failed: ${response.status}`);
    }
    const payload = await response.json();
    renderModelGraph(payload.model_comparison, payload.best_model);
    renderImportanceList(payload.importance_factors);
    renderVisualizations(payload.figures);
    updateMetrics(payload.metrics, payload.best_model);
    updateSegmentCounts(payload.segment_counts);

    const status = document.getElementById('upload-status');
    if (!payload.model_ready) {
      status.textContent = 'Model not found. Run: python -m telecom_churn.pipeline';
    }
  } catch (error) {
    console.error(error);
  }
}

function addInteractions() {
  const toggle = document.getElementById('toggle-features');
  toggle.addEventListener('click', () => {
    const list = document.getElementById('importance-list');
    const isHidden = list.style.display === 'none';
    list.style.display = isHidden ? 'block' : 'none';
    toggle.textContent = isHidden ? 'Hide Importance' : 'Show Importance';
  });

  const fileUpload = document.getElementById('file-upload');
  const analyzeButton = document.getElementById('analyze-button');
  const csvText = document.getElementById('csv-text');
  const status = document.getElementById('upload-status');

  // Tab switching
  const tabBtns = document.querySelectorAll('.tab-btn');
  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      tabBtns.forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel-content').forEach(p => p.classList.remove('active'));
      
      btn.classList.add('active');
      const targetId = btn.getAttribute('data-tab');
      document.getElementById(targetId).classList.add('active');
    });
  });

  // Range sliders display update
  const sliders = [
    { id: 'form-account-length', valId: 'val-account-length' },
    { id: 'form-service-calls', valId: 'val-service-calls' },
    { id: 'form-day-minutes', valId: 'val-day-minutes' },
    { id: 'form-day-calls', valId: 'val-day-calls' }
  ];
  sliders.forEach(slider => {
    const input = document.getElementById(slider.id);
    const display = document.getElementById(slider.valId);
    if (input && display) {
      input.addEventListener('input', () => {
        display.textContent = input.value;
      });
    }
  });

  // Load sample data
  const loadSampleBtn = document.getElementById('load-sample-button');
  if (loadSampleBtn) {
    loadSampleBtn.addEventListener('click', async () => {
      status.textContent = 'Loading sample data...';
      try {
        const response = await fetch('/api/sample');
        if (!response.ok) throw new Error('Failed to fetch sample data');
        const data = await response.json();
        if (data.csv_text) {
          csvText.value = data.csv_text;
          status.textContent = 'Sample data loaded successfully. Click Analyze to run.';
        } else {
          status.textContent = 'No sample data available.';
        }
      } catch (error) {
        console.error(error);
        status.textContent = 'Error loading sample data.';
      }
    });
  }

  // Bulk Analyze handler
  analyzeButton.addEventListener('click', async () => {
    status.textContent = 'Processing dataset...';
    try {
      const formData = new FormData();
      if (fileUpload.files.length) {
        formData.append('file', fileUpload.files[0]);
      } else if (csvText.value.trim()) {
        formData.append('csv_text', csvText.value.trim());
      } else {
        status.textContent = 'Please upload a CSV file or paste dataset text.';
        return;
      }

      const response = await fetch('/api/analyze', {
        method: 'POST',
        body: formData,
      });
      if (!response.ok) {
        const errorBody = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(errorBody.detail || `Server error: ${response.status}`);
      }
      const payload = await response.json();
      renderDatasetResults(payload);
      status.textContent = 'Dataset analyzed successfully.';
    } catch (error) {
      console.error(error);
      status.textContent = error.message || 'Analysis failed. Check browser console for details.';
    }
  });

  // Single Customer Predict handler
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
        const response = await fetch('/api/predict_customer', {
          method: 'POST',
          body: formData
        });
        if (!response.ok) {
          const errData = await response.json().catch(() => ({ detail: response.statusText }));
          throw new Error(errData.detail || `Server error: ${response.status}`);
        }
        const result = await response.json();
        
        // Display single customer result
        document.getElementById('res-customer-id').textContent = result.customer_id;
        const probPct = (result.churn_probability * 100).toFixed(1) + '%';
        document.getElementById('res-probability').textContent = probPct;
        
        const probBar = document.getElementById('res-probability-bar');
        probBar.style.width = probPct;
        if (result.churn_probability >= 0.5) {
          probBar.style.background = 'linear-gradient(90deg, #f43f5e, #fb7185)';
        } else {
          probBar.style.background = 'linear-gradient(90deg, #10b981, #34d399)';
        }
        
        const statusNode = document.getElementById('res-status');
        statusNode.textContent = result.prediction;
        statusNode.className = 'state ' + (result.prediction === 'Churn' ? 'churn' : 'stay');
        
        document.getElementById('res-segment').textContent = result.segment;
        
        const driversList = document.getElementById('res-drivers-list');
        driversList.innerHTML = '';
        result.top_drivers.forEach(driver => {
          const li = document.createElement('li');
          li.textContent = driver;
          driversList.appendChild(li);
        });
        
        document.getElementById('single-result-panel').style.display = 'block';
      } catch (error) {
        console.error(error);
        alert(error.message || 'Prediction failed. Check console.');
      } finally {
        predictSingleBtn.disabled = false;
        predictSingleBtn.textContent = 'Predict Churn Status';
      }
    });
  }
}

function renderDatasetResults(payload) {
  const datasetResults = document.getElementById('dataset-results');
  const resultsTable = document.getElementById('dataset-table');
  const explanationList = document.getElementById('explanation-list');
  const dashboard = document.getElementById('analysis-dashboard');
  const datasetSummary = document.getElementById('dataset-summary');

  resultsTable.innerHTML = '';
  explanationList.innerHTML = '';
  dashboard.innerHTML = '';
  datasetSummary.textContent = `Analyzed ${payload.summary.total_customers} customers with ${payload.summary.churn_rate}% predicted churn rate.`;

  payload.results.slice(0, 25).forEach((row) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${row.customer_id}</td>
      <td>${(row.churn_probability * 100).toFixed(1)}%</td>
      <td>${row.prediction}</td>
      <td>${row.segment}</td>
    `;
    resultsTable.appendChild(tr);
  });

  const total = payload.summary.total_customers;
  const churnRate = payload.summary.churn_rate;
  const loyal = payload.summary.segment_counts.Loyal || 0;
  const atRisk = payload.summary.segment_counts['At Risk'] || 0;
  const dormant = payload.summary.segment_counts.Dormant || 0;

  const loyalPct = total > 0 ? (loyal / total * 100).toFixed(1) : 0;
  const atRiskPct = total > 0 ? (atRisk / total * 100).toFixed(1) : 0;
  const dormantPct = total > 0 ? (dormant / total * 100).toFixed(1) : 0;

  const summary = document.createElement('div');
  summary.className = 'upload-summary-container';
  summary.innerHTML = `
    <h3 style="margin-bottom: 20px;">Uploaded Dataset Summary Dashboard</h3>
    
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px;">
      <div class="stat-card" style="background: var(--surface-strong); border: 1px solid var(--border); border-radius: 16px; padding: 20px;">
        <span style="color: var(--muted); font-size: 0.85rem; text-transform: uppercase;">Total Customers</span>
        <strong style="font-size: 2rem; color: white; display: block; margin-top: 8px;">${total}</strong>
      </div>
      <div class="stat-card" style="background: var(--surface-strong); border: 1px solid var(--border); border-radius: 16px; padding: 20px;">
        <span style="color: var(--muted); font-size: 0.85rem; text-transform: uppercase;">Predicted Churn Rate</span>
        <strong style="font-size: 2rem; color: var(--danger); display: block; margin-top: 8px;">${churnRate}%</strong>
        <div style="height: 6px; background: rgba(255,255,255,0.06); border-radius: 999px; margin-top: 12px; overflow: hidden;">
          <div style="height: 100%; width: ${churnRate}%; background: linear-gradient(90deg, #fb7185, #f43f5e); border-radius: 999px;"></div>
        </div>
      </div>
    </div>

    <div class="segment-breakdown-card" style="background: var(--surface-strong); border: 1px solid var(--border); border-radius: 16px; padding: 20px; margin-bottom: 24px;">
      <strong style="display: block; color: #cbd5e1; margin-bottom: 16px;">Predicted Segment Breakdown</strong>
      <div style="display: flex; flex-direction: column; gap: 14px;">
        <div>
          <div style="display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 6px;">
            <span style="color: var(--success); font-weight: 600;">Loyal Customers</span>
            <span>${loyal} (${loyalPct}%)</span>
          </div>
          <div style="height: 8px; background: rgba(255,255,255,0.06); border-radius: 999px; overflow: hidden;">
            <div style="height: 100%; width: ${loyalPct}%; background: var(--success); border-radius: 999px;"></div>
          </div>
        </div>
        
        <div>
          <div style="display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 6px;">
            <span style="color: var(--danger); font-weight: 600;">At Risk Customers</span>
            <span>${atRisk} (${atRiskPct}%)</span>
          </div>
          <div style="height: 8px; background: rgba(255,255,255,0.06); border-radius: 999px; overflow: hidden;">
            <div style="height: 100%; width: ${atRiskPct}%; background: var(--danger); border-radius: 999px;"></div>
          </div>
        </div>

        <div>
          <div style="display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 6px;">
            <span style="color: #60a5fa; font-weight: 600;">Dormant Customers</span>
            <span>${dormant} (${dormantPct}%)</span>
          </div>
          <div style="height: 8px; background: rgba(255,255,255,0.06); border-radius: 999px; overflow: hidden;">
            <div style="height: 100%; width: ${dormantPct}%; background: #60a5fa; border-radius: 999px;"></div>
          </div>
        </div>
      </div>
    </div>
  `;
  dashboard.appendChild(summary);

  payload.explanations.slice(0, 10).forEach((explanation) => {
    const li = document.createElement('li');
    li.textContent = `${explanation.customer_id}: ${explanation.top_drivers.join(', ')}`;
    explanationList.appendChild(li);
  });
  datasetResults.style.display = 'block';
}

window.addEventListener('DOMContentLoaded', () => {
  renderSegmentTable();
  renderSqlReports();
  addInteractions();
  loadDashboard();
});
