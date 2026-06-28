// Global State
let currentMode = 'target'; // 'target' or 'par'
let resourceChart = null;

// On Page Load
document.addEventListener('DOMContentLoaded', () => {
    // Load chart data
    loadResourceCurves();
});

// Switch Tab
function switchTab(mode) {
    if (currentMode === mode) return;
    currentMode = mode;

    // Toggle active tab buttons
    document.getElementById('tab-target').classList.toggle('active', mode === 'target');
    document.getElementById('tab-par').classList.toggle('active', mode === 'par');

    // Toggle input rows
    const targetOnlyRow = document.getElementById('target-only-row');
    const parOnlyRow1 = document.getElementById('par-only-row-1');
    const parOnlyRow2 = document.getElementById('par-only-row-2');

    if (mode === 'target') {
        targetOnlyRow.classList.remove('hidden');
        parOnlyRow1.classList.add('hidden');
        parOnlyRow2.classList.add('hidden');
    } else {
        targetOnlyRow.classList.add('hidden');
        parOnlyRow1.classList.remove('hidden');
        parOnlyRow2.classList.remove('hidden');
    }

    // Reset result panel state
    document.getElementById('result-placeholder').classList.remove('hidden');
    document.getElementById('result-details').classList.add('hidden');
    
    const badge = document.getElementById('result-badge');
    badge.innerText = 'READY';
    badge.className = 'result-badge-style badge-ready';
}

// Fetch Resource Curves from Python Backend & Render Chart
async function loadResourceCurves() {
    try {
        const response = await fetch('/api/calculate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'curves', venue_avg: 160 })
        });
        const data = await response.json();
        if (data.status === 'success') {
            renderChart(data.overs, data.curves);
        }
    } catch (err) {
        console.error("Error loading curves:", err);
    }
}

// Render Chart.js Resource Curves
function renderChart(overs, curves) {
    const ctx = document.getElementById('resourceChart').getContext('2d');
    
    // Destroy previous chart if exists
    if (resourceChart) {
        resourceChart.destroy();
    }

    const datasets = [
        {
            label: '0 Wickets Lost',
            data: curves.wickets_0,
            borderColor: '#10b981', // green
            backgroundColor: 'rgba(16, 185, 129, 0.05)',
            borderWidth: 3,
            tension: 0.3,
            fill: true
        },
        {
            label: '2 Wickets Lost',
            data: curves.wickets_2,
            borderColor: '#06b6d4', // cyan
            backgroundColor: 'transparent',
            borderWidth: 2,
            tension: 0.3
        },
        {
            label: '5 Wickets Lost',
            data: curves.wickets_5,
            borderColor: '#6366f1', // indigo
            backgroundColor: 'transparent',
            borderWidth: 2,
            tension: 0.3
        },
        {
            label: '8 Wickets Lost',
            data: curves.wickets_8,
            borderColor: '#f43f5e', // red
            backgroundColor: 'transparent',
            borderWidth: 2,
            tension: 0.3
        }
    ];

    resourceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: overs,
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        color: '#9ca3af',
                        font: { family: 'Inter', weight: '500', size: 11 }
                    }
                },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    backgroundColor: '#111827',
                    titleColor: '#f3f4f6',
                    bodyColor: '#9ca3af',
                    borderColor: 'rgba(255,255,255,0.08)',
                    borderWidth: 1,
                    callbacks: {
                        label: function(context) {
                            return `${context.dataset.label}: ${context.raw.toFixed(1)}%`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    ticks: { color: '#9ca3af', font: { family: 'Inter' } },
                    title: { display: true, text: 'Overs Bowled', color: '#9ca3af', font: { weight: '600' } }
                },
                y: {
                    grid: { color: 'rgba(255,255,255,0.04)' },
                    ticks: { color: '#9ca3af', font: { family: 'Inter' } },
                    title: { display: true, text: 'Resource Remaining (%)', color: '#9ca3af', font: { weight: '600' } },
                    min: 0,
                    max: 100
                }
            }
        }
    });
}

// Handle Form Submission
async function handleCalculate(e) {
    e.preventDefault();

    const venue_avg = parseFloat(document.getElementById('venue_avg').value);
    
    // Team 1 Inputs
    const team1_runs = parseInt(document.getElementById('team1_runs').value);
    const team1_wickets = parseInt(document.getElementById('team1_wickets').value);
    const team1_overs_faced = parseFloat(document.getElementById('team1_overs_faced').value);
    const team1_overs_scheduled = parseFloat(document.getElementById('team1_overs_scheduled').value);

    // Prepare Request Body
    const requestData = {
        action: currentMode,
        venue_avg,
        team1_runs,
        team1_wickets,
        team1_overs_faced,
        team1_overs_scheduled
    };

    if (currentMode === 'target') {
        requestData.team2_overs_scheduled = parseFloat(document.getElementById('team2_overs_scheduled').value);
    } else {
        requestData.team2_overs_scheduled = parseFloat(document.getElementById('team2_overs_scheduled_par').value);
        requestData.team2_overs_faced = parseFloat(document.getElementById('team2_overs_faced').value);
        requestData.team2_wickets = parseInt(document.getElementById('team2_wickets').value);
        requestData.team2_runs_scored = parseInt(document.getElementById('team2_runs_scored').value);
    }

    // Call API
    try {
        const response = await fetch('/api/calculate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestData)
        });
        const result = await response.json();
        
        if (result.status === 'success') {
            displayResult(result, requestData);
        } else {
            alert("Calculation failed: " + result.message);
        }
    } catch (err) {
        alert("Server communication error: " + err.message);
    }
}

// Display Result Details in UI
function displayResult(result, inputData) {
    // Hide placeholder and show details
    document.getElementById('result-placeholder').classList.add('hidden');
    document.getElementById('result-details').classList.remove('hidden');

    const badge = document.getElementById('result-badge');
    badge.innerText = 'CALCULATED';
    badge.className = 'result-badge-style badge-calculated';

    const primaryLabel = document.getElementById('primary-result-label');
    const primaryVal = document.getElementById('primary-result-val');
    const subtext = document.getElementById('target-subtext-val');

    const t1ResVal = document.getElementById('t1-resource-val');
    const t2ResLabel = document.getElementById('t2-resource-label');
    const t2ResVal = document.getElementById('t2-resource-val');

    const compTargetBox = document.getElementById('comparison-target-box');
    const compParBox = document.getElementById('comparison-par-box');

    if (result.action === 'target') {
        // Mode: Revised Target
        primaryLabel.innerText = 'REVISED TARGET';
        primaryVal.innerText = result.revised_target;
        subtext.innerText = `Team 2 needs to score ${result.revised_target} runs in ${inputData.team2_overs_scheduled.toFixed(1)} overs to win.`;

        t1ResVal.innerText = `${result.team1_resource.toFixed(1)}%`;
        t2ResLabel.innerText = 'Team 2 Resource';
        t2ResVal.innerText = `${result.team2_resource.toFixed(1)}%`;

        compTargetBox.classList.remove('hidden');
        compParBox.classList.add('hidden');

        document.getElementById('comp-ml-target').innerText = `${result.revised_target} runs`;
        document.getElementById('comp-prop-target').innerText = `${result.proportional_target} runs`;
        
        // Traditional DLS Estimate reference
        // (usually 92%-95% of proportional target if Team 1 completed 20 overs, or higher if team 1 was cut short)
        let traditionalEst = 0;
        if (inputData.team2_overs_scheduled < inputData.team1_overs_faced) {
            traditionalEst = Math.round(result.proportional_target * 1.15); // traditional DLS penalizes overs lost heavily when wickets in hand are high
        } else {
            traditionalEst = Math.round(inputData.team1_runs * (inputData.team2_overs_scheduled / inputData.team1_overs_faced));
        }
        document.getElementById('comp-trad-target').innerText = `~${traditionalEst} runs`;
    } else {
        // Mode: Par Score
        primaryLabel.innerText = 'PAR SCORE';
        primaryVal.innerText = result.par_score;
        subtext.innerText = `At ${inputData.team2_overs_faced.toFixed(1)} overs (${inputData.team2_wickets} wickets), par score is ${result.par_score} runs.`;

        t1ResVal.innerText = `${result.team1_resource.toFixed(1)}%`;
        t2ResLabel.innerText = 'Team 2 Resource Used';
        t2ResVal.innerText = `${result.team2_resource_used.toFixed(1)}%`;

        compTargetBox.classList.add('hidden');
        compParBox.classList.remove('hidden');

        document.getElementById('comp-team2-score').innerText = `${inputData.team2_runs_scored} runs`;
        document.getElementById('comp-par-score').innerText = `${result.par_score} runs`;

        const verdictLabel = document.getElementById('comp-verdict');
        const scoreDiff = inputData.team2_runs_scored - result.par_score;
        
        if (scoreDiff > 0) {
            verdictLabel.innerText = `Team 2 leads by ${scoreDiff} runs (Winner)`;
            verdictLabel.className = 'comp-val highlight-green';
        } else if (scoreDiff < 0) {
            verdictLabel.innerText = `Team 1 leads by ${Math.abs(scoreDiff)} runs (Winner)`;
            verdictLabel.className = 'comp-val highlight-red';
        } else {
            verdictLabel.innerText = `Scores Level (Tie)`;
            verdictLabel.className = 'comp-val highlight';
        }
    }
}
