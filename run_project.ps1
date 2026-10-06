$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=========================================="
Write-Host "       WORLD-MODEL LAB PIPELINE"
Write-Host "=========================================="
Write-Host ""

Write-Host "1. Generating dataset..."
python -m data.generate_dataset

Write-Host ""
Write-Host "2. Training baseline..."
python -m models.baseline

Write-Host ""
Write-Host "3. Training world model..."
python -m models.train

Write-Host ""
Write-Host "4. Making prediction..."
python -m models.predict

Write-Host ""
Write-Host "5. Discovering temporal relationships..."
python -m causal.discovery

Write-Host ""
Write-Host "6. Running counterfactual..."
python -m counterfactual.simulate

Write-Host ""
Write-Host "7. Evaluating model..."
python -m evaluation.metrics

Write-Host ""
Write-Host "=========================================="
Write-Host "       PIPELINE COMPLETE"
Write-Host "=========================================="
Write-Host ""

Write-Host "Start dashboard:"
Write-Host "python -m streamlit run dashboard/app.py"

Write-Host ""

Write-Host "Start API:"
Write-Host "python -m uvicorn api.main:app --reload"

Write-Host ""