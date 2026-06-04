# MLOps Project - Interview Cheat Sheet (1-Page)

## 30-Second Elevator Pitch
*"I built an MLOps-ready housing price prediction pipeline that demonstrates production ML operations: preprocessing, model training, MLflow tracking, drift detection, automated retraining, FastAPI serving, and containerized deployment. The dataset is synthetic by design, so the project proves the MLOps workflow; in production, the same pipeline would consume real listing or transaction data."*

**Important scope note:** This is an MLOps demonstration with synthetic data, not a market-grade valuation engine. Synthetic `production.csv` simulates drift so the monitoring and retraining mechanism can be tested repeatably.

---

## Core Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Model** | Random Forest (100 trees) | Regression (predict house prices) |
| **Data** | 1000 reference + 200 drifted synthetic samples | Training baseline + production simulation |
| **Preprocessing** | Scikit-Learn Pipeline | Scaling, imputation, one-hot encoding |
| **Tracking** | MLflow + SQLite | Log all experiments, metrics, artifacts |
| **Drift Detection** | Statistical tests (mean/std) | Detect when production data shifts |
| **API** | FastAPI + Pydantic | REST endpoints for predictions |
| **Deployment** | Docker + Docker Compose | Containerized, ready for production |
| **CI/CD** | GitHub Actions | Automated weekly monitoring |

---

## Model Choice: Random Forest

**Why RF?** 
- Handles non-linear relationships (real estate pricing)
- Robust to outliers (multiple trees vote)
- Fast inference (good for API)
- Feature importance insights
- Parallelizable training

**Configuration:**
```python
RandomForestRegressor(n_estimators=100, max_depth=15)
# 100 trees = good balance of accuracy vs overfitting
# max_depth=15 = prevents memorizing training data
```

**Current Performance:**
- RMSE: ~$128K
- MAE: ~$101K
- R²: ~0.68

---

## Data Pipeline

```
Raw Data → Features Extracted → StandardScaler + OneHotEncoder
→ Train (80%) / Test (20%) → Model Training → Evaluation
```

**Features:**
- Numeric: sqft, bedrooms, bathrooms, age_of_house, parking, floor, nearby_school, nearby_metro
- Categorical: location, city, area, property_type, furnishing, condition
- **price** (target)

---

## How Drift Detection Works

```
Reference Distribution:       Synthetic Production Distribution:
baseline sqft/price mix       shifted sqft/price/property mix
                              Simulated degradation → Retrain

Algorithm:
1. Calculate mean difference: |prod_mean - ref_mean| / ref_mean
2. If > 20% for any feature → DRIFT DETECTED ✓
3. Trigger retraining pipeline
4. Combine reference + production data
5. Train new model
6. Update API with new model
```

---

## Experiment Tracking (MLflow)

**What gets logged:**
```
Run 1: Initial Training
├─ Params: n_estimators=100, max_depth=15
├─ Metrics: RMSE≈128K, MAE≈101K, R²≈0.68
├─ Artifacts: model.pkl, preprocessor.pkl
└─ Run ID: 9468aae185e64becbdea01f141b39ef3

Run 2: After Drift (Retraining)
├─ Params: n_estimators=100, max_depth=15
├─ Metrics: RMSE=63864.52, MAE=51127.59, R²=0.44
├─ Artifacts: model.pkl, preprocessor.pkl (updated)
└─ Run ID: 87faa0ee1cbf42ae83bae6b46c3ffef0
```

**Why MLflow?**
- Centralized experiment tracking
- Automatic artifact storage
- Web UI for visualization
- Easy to compare runs
- Reproducible results

---

## REST API Endpoints

```bash
# Health Check
GET /health
→ {"status": "healthy", "model_loaded": true}

# Make Prediction
POST /predict
Body: {"sqft": 2500, "bedrooms": 4, "bathrooms": 2.5, "age_of_house": 10, "parking": 1, "floor": 5, "nearby_school": 1, "nearby_metro": 1, "location": "Bandra", "city": "Mumbai", "area": "West Mumbai", "property_type": "Apartment", "furnishing": "Semi-furnished", "condition": "Good"}
→ {"predicted_price": 295909.22, "model_version": "v1.0"}

# API Documentation
GET /docs → Swagger UI (auto-generated)
```

---

## Deployment Options

| Option | Use Case |
|--------|----------|
| **Docker** | Development/testing |
| **Docker Compose** | Local multi-service setup |
| **Kubernetes** | Enterprise/scalable |
| **AWS SageMaker** | Managed cloud ML |
| **GCP Cloud Run** | Serverless predictions |
| **Azure App Service** | Microsoft cloud |

---

## Retraining Workflow

```
┌─ Monitor Production Data (daily/weekly)
│  └─ Compare with baseline
│     ├─ NO DRIFT → Continue monitoring
│     └─ DRIFT DETECTED ↓
├─ Trigger Retraining
│  └─ Combine reference + production data
│     ├─ Preprocess
│     ├─ Train new model
│     ├─ Evaluate
│     ├─ Log to MLflow
│     └─ Update artifacts
└─ API auto-reloads new model (no downtime)
```

---

## Interview Key Points to Emphasize

1. **Production-Ready**: Not just a script—follows software engineering best practices
2. **Automated**: No manual intervention (except initial setup)
3. **Scalable**: Can handle larger datasets with same architecture
4. **Monitored**: Tracks data quality, model performance, and system health
5. **Reproducible**: Everything tracked in git and MLflow
6. **Documented**: README, ARCHITECTURE, DEPLOYMENT guides

---

## Quick Answers to Common Questions

**Q: Why Random Forest over Linear Regression?**
A: RF handles non-linear relationships (sqft has diminishing returns on price). Also more robust to outliers without feature scaling.

**Q: How do you prevent model overfitting?**
A: max_depth=15 limits tree depth. Test set (20%) validates generalization. Drift detection catches performance degradation.

**Q: What if data keeps drifting?**
A: In this demo, drift is simulated. In production, I would investigate the real source: market change, data quality issue, new property mix, or collection pipeline change. Then I would retrain only when the new labeled data is trustworthy.

**Q: Is the data real?**
A: No. It is synthetic to demonstrate MLOps repeatably. Real deployment would replace `production.csv` with real listing or transaction data, and retraining would require actual `price` labels.

**Q: Can this handle real-time predictions?**
A: Yes! API latency < 50ms. Can add caching (Redis) for identical requests.

**Q: How would you scale to millions of predictions?**
A: Kubernetes auto-scaling, load balancer, Redis caching, async endpoints, database optimization.

---

## Code Locations Quick Reference

| What | File | Function |
|------|------|----------|
| Generate data | `src/preprocess.py` | `initialize_datasets()` |
| Train model | `src/train.py` | `ModelTrainer.full_pipeline()` |
| Detect drift | `src/monitor.py` | `DriftMonitor.detect_drift()` |
| Retrain | `src/monitor.py` | `DriftMonitor.trigger_retraining()` |
| Make predictions | `api/main.py` | `/predict` endpoint |
| Run setup | `setup.py` | Full demo |

---

## Stats to Remember

- **1,000** reference samples
- **200** synthetic production samples with intentional drift
- **100** decision trees in Random Forest
- **14** raw input features
- **~0.68** R² score
- **~$128K** RMSE
- **2** MLflow experiments created
- **0** lines of Jupyter (production code!)

---

## Things That Make This "Production-Ready"

✓ Modular code (separate concerns)
✓ Error handling & validation
✓ Logging & monitoring
✓ Experiment tracking
✓ Automated retraining
✓ Docker containerization
✓ CI/CD pipeline
✓ Comprehensive documentation
✓ Type hints (Pydantic)
✓ Reproducible (seeds, versions)

---

## Final Demo (if asked)

```bash
# 1. Show structure
tree src/ api/ -L 1

# 2. Show API running
curl http://localhost:8000/health

# 3. Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sqft":2500,"bedrooms":4,"bathrooms":2.5,"age_of_house":10,"parking":1,"floor":5,"nearby_school":1,"nearby_metro":1,"location":"Bandra","city":"Mumbai","area":"West Mumbai","property_type":"Apartment","furnishing":"Semi-furnished","condition":"Good"}'

# 4. Show MLflow
mlflow ui  # Open http://localhost:5000

# 5. Show monitoring
python src/monitor.py  # Shows drift detection & retraining
```

---

**Remember**: Be honest about synthetic data, then emphasize that the MLOps pipeline is the real engineering value.
