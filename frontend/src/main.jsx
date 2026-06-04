import React, { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity,
  BarChart3,
  BedDouble,
  Building2,
  Car,
  Gauge,
  Home,
  Layers,
  MapPin,
  Ruler,
  School,
  Sparkles,
  Stethoscope,
  Train,
  TimerReset,
  Wallet,
  Wrench,
} from 'lucide-react';
import './styles.css';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

const cityAreas = {
  Mumbai: {
    'South Mumbai': ['Colaba', 'Worli', 'Lower Parel'],
    'West Mumbai': ['Bandra', 'Andheri', 'Juhu'],
    'Central Mumbai': ['Dadar', 'Chembur', 'Powai'],
  },
  Bangalore: {
    'East Bangalore': ['Whitefield', 'Marathahalli', 'Indiranagar'],
    'South Bangalore': ['Jayanagar', 'HSR Layout', 'Koramangala'],
    'North Bangalore': ['Hebbal', 'Yelahanka', 'Thanisandra'],
  },
  Delhi: {
    'South Delhi': ['Saket', 'Vasant Kunj', 'Greater Kailash'],
    'West Delhi': ['Janakpuri', 'Rajouri Garden', 'Dwarka'],
    'Central Delhi': ['Karol Bagh', 'Connaught Place', 'Patel Nagar'],
  },
  Hyderabad: {
    'West Hyderabad': ['Gachibowli', 'Madhapur', 'Kondapur'],
    'Central Hyderabad': ['Banjara Hills', 'Jubilee Hills', 'Begumpet'],
    'East Hyderabad': ['Uppal', 'Nagole', 'LB Nagar'],
  },
};

const presets = [
  {
    name: 'Starter Home',
    sqft: 1250,
    bedrooms: 2,
    bathrooms: 1.5,
    age_of_house: 22,
    parking: 1,
    floor: 3,
    nearby_school: 1,
    nearby_metro: 0,
    city: 'Hyderabad',
    area: 'East Hyderabad',
    location: 'Nagole',
    property_type: 'Apartment',
    furnishing: 'Unfurnished',
    condition: 'Average',
  },
  {
    name: 'Family Upgrade',
    sqft: 2450,
    bedrooms: 4,
    bathrooms: 2.5,
    age_of_house: 9,
    parking: 2,
    floor: 8,
    nearby_school: 1,
    nearby_metro: 1,
    city: 'Bangalore',
    area: 'South Bangalore',
    location: 'HSR Layout',
    property_type: 'Apartment',
    furnishing: 'Semi-furnished',
    condition: 'Good',
  },
  {
    name: 'New Luxury',
    sqft: 4100,
    bedrooms: 5,
    bathrooms: 4,
    age_of_house: 1,
    parking: 3,
    floor: 12,
    nearby_school: 1,
    nearby_metro: 1,
    city: 'Mumbai',
    area: 'West Mumbai',
    location: 'Bandra',
    property_type: 'Villa',
    furnishing: 'Furnished',
    condition: 'Excellent',
  },
  {
    name: 'Urban Classic',
    sqft: 1800,
    bedrooms: 3,
    bathrooms: 2,
    age_of_house: 48,
    parking: 1,
    floor: 4,
    nearby_school: 1,
    nearby_metro: 1,
    city: 'Delhi',
    area: 'Central Delhi',
    location: 'Karol Bagh',
    property_type: 'Independent House',
    furnishing: 'Semi-furnished',
    condition: 'Needs Renovation',
  },
];

const initialFeatures = {
  sqft: 2500,
  bedrooms: 3,
  bathrooms: 2.5,
  age_of_house: 10,
  parking: 1,
  floor: 5,
  nearby_school: 1,
  nearby_metro: 1,
  city: 'Mumbai',
  area: 'West Mumbai',
  location: 'Bandra',
  property_type: 'Apartment',
  furnishing: 'Semi-furnished',
  condition: 'Good',
};

function formatCurrency(value) {
  if (value == null || Number.isNaN(Number(value))) return '$0';
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 0,
  }).format(value);
}

function clamp(value, min, max) {
  return Math.min(Math.max(Number(value), min), max);
}

function FieldControl({ icon: Icon, label, value, min, max, step, suffix, onChange }) {
  const pct = ((value - min) / (max - min)) * 100;

  return (
    <label className="field-control">
      <span className="field-label">
        <Icon size={18} />
        {label}
        <strong>
          {value}
          {suffix}
        </strong>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ '--fill': `${pct}%` }}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}

function SelectControl({ icon: Icon, label, value, options, onChange }) {
  return (
    <label className="select-control">
      <span className="field-label">
        <Icon size={18} />
        {label}
      </span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {options.map((option) => (
          <option key={option} value={option}>{option}</option>
        ))}
      </select>
    </label>
  );
}

function App() {
  const [features, setFeatures] = useState(initialFeatures);
  const [health, setHealth] = useState({ state: 'checking', detail: 'Checking API health' });
  const [prediction, setPrediction] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const pricePerSqft = useMemo(() => {
    if (!prediction?.predicted_price) return 0;
    return prediction.predicted_price / prediction.features.sqft;
  }, [prediction]);

  const modelReadiness = health.state === 'healthy' ? 100 : health.state === 'checking' ? 48 : 18;
  const areaOptions = Object.keys(cityAreas[features.city]);
  const locationOptions = cityAreas[features.city][features.area] || [];

  async function checkHealth() {
    setHealth({ state: 'checking', detail: 'Checking API health' });
    try {
      const response = await fetch(`${API_BASE}/health`);
      if (!response.ok) {
        throw new Error(`API returned ${response.status}`);
      }
      const data = await response.json();
      setHealth({
        state: 'healthy',
        detail: data.model_loaded && data.preprocessor_loaded
          ? 'Model and preprocessor are loaded'
          : 'API is reachable but artifacts are incomplete',
      });
    } catch (err) {
      setHealth({
        state: 'offline',
        detail: err.message || 'API is not reachable',
      });
    }
  }

  async function submitPrediction(event) {
    event?.preventDefault();
    setLoading(true);
    setError('');

    const payload = {
      sqft: clamp(features.sqft, 500, 10000),
      bedrooms: clamp(features.bedrooms, 1, 10),
      bathrooms: clamp(features.bathrooms, 1, 10),
      age_of_house: clamp(features.age_of_house, 0, 150),
      parking: clamp(features.parking, 0, 5),
      floor: clamp(features.floor, 0, 60),
      nearby_school: clamp(features.nearby_school, 0, 1),
      nearby_metro: clamp(features.nearby_metro, 0, 1),
      city: features.city,
      area: features.area,
      location: features.location,
      property_type: features.property_type,
      furnishing: features.furnishing,
      condition: features.condition,
    };

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction request failed');
      }

      setPrediction(data);
      setHistory((items) => [
        { ...data, id: crypto.randomUUID(), createdAt: new Date().toLocaleTimeString() },
        ...items,
      ].slice(0, 5));
    } catch (err) {
      setError(err.message || 'Prediction request failed');
    } finally {
      setLoading(false);
    }
  }

  function updateFeature(key, value) {
    setFeatures((current) => {
      if (key === 'city') {
        const nextArea = Object.keys(cityAreas[value])[0];
        return {
          ...current,
          city: value,
          area: nextArea,
          location: cityAreas[value][nextArea][0],
        };
      }

      if (key === 'area') {
        return {
          ...current,
          area: value,
          location: cityAreas[current.city][value][0],
        };
      }

      return { ...current, [key]: value };
    });
  }

  useEffect(() => {
    checkHealth();
  }, []);

  return (
    <main className="app-shell">
      <section className="workspace">
        <div className="topbar">
          <div>
            <span className="eyebrow">MLOps Console</span>
            <h1>Housing Price Prediction</h1>
          </div>
          <button className="icon-button" onClick={checkHealth} aria-label="Refresh API health" title="Refresh API health">
            <TimerReset size={20} />
          </button>
        </div>

        <div className="status-strip">
          <div className={`health-pill ${health.state}`}>
            <Stethoscope size={18} />
            <span>{health.state}</span>
          </div>
          <p>{health.detail}</p>
          <code>{API_BASE}</code>
        </div>

        <div className="main-grid">
          <form className="control-panel" onSubmit={submitPrediction}>
            <div className="panel-heading">
              <div>
                <span className="eyebrow">Inference Inputs</span>
                <h2>Feature Controls</h2>
              </div>
              <Home size={24} />
            </div>

            <div className="preset-row">
              {presets.map((preset) => (
                <button
                  type="button"
                  key={preset.name}
                  className="preset-button"
                  onClick={() => setFeatures(preset)}
                >
                  {preset.name}
                </button>
              ))}
            </div>

            <FieldControl
              icon={Ruler}
              label="Square feet"
              value={features.sqft}
              min={500}
              max={10000}
              step={50}
              suffix=""
              onChange={(value) => updateFeature('sqft', value)}
            />
            <FieldControl
              icon={BedDouble}
              label="Bedrooms"
              value={features.bedrooms}
              min={1}
              max={10}
              step={1}
              suffix=""
              onChange={(value) => updateFeature('bedrooms', value)}
            />
            <FieldControl
              icon={Sparkles}
              label="Bathrooms"
              value={features.bathrooms}
              min={1}
              max={10}
              step={0.5}
              suffix=""
              onChange={(value) => updateFeature('bathrooms', value)}
            />
            <FieldControl
              icon={Activity}
              label="House age"
              value={features.age_of_house}
              min={0}
              max={150}
              step={1}
              suffix=" yr"
              onChange={(value) => updateFeature('age_of_house', value)}
            />
            <div className="select-grid">
              <SelectControl
                icon={Building2}
                label="City"
                value={features.city}
                options={Object.keys(cityAreas)}
                onChange={(value) => updateFeature('city', value)}
              />
              <SelectControl
                icon={MapPin}
                label="Area"
                value={features.area}
                options={areaOptions}
                onChange={(value) => updateFeature('area', value)}
              />
              <SelectControl
                icon={MapPin}
                label="Location"
                value={features.location}
                options={locationOptions}
                onChange={(value) => updateFeature('location', value)}
              />
              <SelectControl
                icon={Home}
                label="Property type"
                value={features.property_type}
                options={['Apartment', 'Independent House', 'Villa', 'Studio']}
                onChange={(value) => updateFeature('property_type', value)}
              />
              <SelectControl
                icon={Sparkles}
                label="Furnishing"
                value={features.furnishing}
                options={['Unfurnished', 'Semi-furnished', 'Furnished']}
                onChange={(value) => updateFeature('furnishing', value)}
              />
              <SelectControl
                icon={Wrench}
                label="Condition"
                value={features.condition}
                options={['Needs Renovation', 'Average', 'Good', 'Excellent']}
                onChange={(value) => updateFeature('condition', value)}
              />
            </div>
            <div className="compact-controls">
              <FieldControl
                icon={Car}
                label="Parking"
                value={features.parking}
                min={0}
                max={5}
                step={1}
                suffix=""
                onChange={(value) => updateFeature('parking', value)}
              />
              <FieldControl
                icon={Layers}
                label="Floor"
                value={features.floor}
                min={0}
                max={60}
                step={1}
                suffix=""
                onChange={(value) => updateFeature('floor', value)}
              />
              <FieldControl
                icon={School}
                label="Nearby school"
                value={features.nearby_school}
                min={0}
                max={1}
                step={1}
                suffix=""
                onChange={(value) => updateFeature('nearby_school', value)}
              />
              <FieldControl
                icon={Train}
                label="Nearby metro"
                value={features.nearby_metro}
                min={0}
                max={1}
                step={1}
                suffix=""
                onChange={(value) => updateFeature('nearby_metro', value)}
              />
            </div>

            <button className="primary-button" type="submit" disabled={loading}>
              <Wallet size={20} />
              {loading ? 'Predicting...' : 'Run Prediction'}
            </button>

            {error ? <p className="error-text">{error}</p> : null}
          </form>

          <section className="results-panel">
            <div className="metric-card hero-metric">
              <span className="eyebrow">Predicted Price</span>
              <strong>{formatCurrency(prediction?.predicted_price)}</strong>
              <small>{prediction ? `Model ${prediction.model_version}` : 'Run a prediction to populate this estimate'}</small>
            </div>

            <div className="metric-grid">
              <div className="metric-card">
                <Gauge size={20} />
                <span>Readiness</span>
                <strong>{modelReadiness}%</strong>
                <div className="mini-bar">
                  <span style={{ width: `${modelReadiness}%` }} />
                </div>
              </div>
              <div className="metric-card">
                <BarChart3 size={20} />
                <span>Price / sqft</span>
                <strong>{formatCurrency(pricePerSqft)}</strong>
                <div className="mini-bar accent">
                  <span style={{ width: `${Math.min(pricePerSqft / 8, 100)}%` }} />
                </div>
              </div>
            </div>

            <div className="visual-card">
              <div className="house-visual" aria-hidden="true">
                <span className="roof" />
                <span className="body" />
                <span className="door" />
                <span className="window left" />
                <span className="window right" />
              </div>
              <div>
                <span className="eyebrow">Active Scenario</span>
                <h2>{features.location}, {features.city}</h2>
                <p>{features.sqft.toLocaleString()} sqft · {features.bedrooms} bed · {features.property_type}</p>
              </div>
            </div>
          </section>
        </div>

        <section className="history-panel">
          <div className="panel-heading compact">
            <div>
              <span className="eyebrow">Recent Runs</span>
              <h2>Prediction History</h2>
            </div>
          </div>
          {history.length === 0 ? (
            <p className="empty-state">No predictions yet. Run one from the controls above.</p>
          ) : (
            <div className="history-list">
              {history.map((item) => (
                <button
                  type="button"
                  className="history-item"
                  key={item.id}
                  onClick={() => setFeatures(item.features)}
                >
                  <span>{item.createdAt}</span>
                  <strong>{formatCurrency(item.predicted_price)}</strong>
                  <small>{item.features.location} · {item.features.sqft} sqft · {item.features.bedrooms} bd</small>
                </button>
              ))}
            </div>
          )}
        </section>
      </section>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
