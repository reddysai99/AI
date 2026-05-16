import React, { useState, useRef } from 'react';
import { UploadCloud, Activity, Brain, RefreshCw, CheckCircle2, MapPin, Phone, Mail, User, Building2, Heart, ShieldCheck, Apple, Droplets, Moon, Dumbbell, Stethoscope, Sparkles, Zap, ScanLine, ArrowRight } from 'lucide-react';

/* ─── Precautions & Diet data per tumor type ─── */
const HEALTH_GUIDANCE = {
  'Glioma': {
    precautions: [
      'Schedule immediate consultation with a neuro-oncologist',
      'Avoid high-intensity physical activities until cleared by your doctor',
      'Monitor for symptoms like persistent headaches, seizures, or vision changes',
      'Keep a daily symptom journal to track any neurological changes',
      'Avoid exposure to radiation and harmful chemicals',
      'Ensure regular MRI follow-ups as recommended by your specialist',
    ],
    diet: [
      { icon: 'apple', title: 'Anti-inflammatory Foods', desc: 'Include turmeric, berries, leafy greens, and fatty fish rich in omega-3s' },
      { icon: 'droplets', title: 'Stay Hydrated', desc: 'Drink 8-10 glasses of water daily; avoid excessive caffeine and alcohol' },
      { icon: 'moon', title: 'Antioxidant-Rich Diet', desc: 'Eat colorful fruits and vegetables — blueberries, spinach, broccoli, tomatoes' },
      { icon: 'dumbbell', title: 'Protein for Recovery', desc: 'Lean proteins like chicken, fish, eggs, lentils to support tissue repair' },
    ],
  },
  'Meningioma': {
    precautions: [
      'Consult a neurosurgeon to discuss monitoring vs treatment options',
      'Avoid blood-thinning supplements unless prescribed by your doctor',
      'Report any new or worsening symptoms promptly — headache, weakness, numbness',
      'Maintain regular neurological check-ups and imaging schedules',
      'Manage stress levels as it can exacerbate symptoms',
      'Avoid unnecessary exposure to dental or medical X-rays',
    ],
    diet: [
      { icon: 'apple', title: 'Whole Foods Focus', desc: 'Prioritize whole grains, fresh vegetables, and natural unprocessed foods' },
      { icon: 'droplets', title: 'Reduce Sodium', desc: 'Lower salt intake to help manage potential swelling and blood pressure' },
      { icon: 'moon', title: 'Vitamin D & Calcium', desc: 'Include dairy, fortified cereals, and get moderate sunlight exposure' },
      { icon: 'dumbbell', title: 'Healthy Fats', desc: 'Avocados, nuts, olive oil — support brain health and reduce inflammation' },
    ],
  },
  'Pituitary': {
    precautions: [
      'Consult an endocrinologist to evaluate hormonal levels',
      'Monitor for vision changes, especially peripheral vision loss',
      'Track hormonal symptoms — fatigue, weight changes, mood shifts',
      'Take prescribed hormone therapy medication consistently',
      'Avoid skipping meals as it can affect hormonal balance',
      'Get regular blood tests to monitor hormone levels',
    ],
    diet: [
      { icon: 'apple', title: 'Hormone-Balancing Foods', desc: 'Flaxseeds, soy products, cruciferous vegetables help regulate hormones' },
      { icon: 'droplets', title: 'Balanced Blood Sugar', desc: 'Eat small frequent meals with complex carbs, protein, and healthy fats' },
      { icon: 'moon', title: 'Iodine & Selenium', desc: 'Include seafood, Brazil nuts, and seaweed to support thyroid function' },
      { icon: 'dumbbell', title: 'Limit Processed Sugar', desc: 'Reduce sugary drinks and snacks to maintain stable energy and hormones' },
    ],
  },
  'No Tumor': {
    precautions: [
      'Continue regular health check-ups and preventive screenings',
      'Maintain a healthy and active lifestyle',
      'Manage stress through meditation, yoga, or breathing exercises',
      'Get 7-8 hours of quality sleep every night',
      'If symptoms persist, consider a second opinion or further tests',
      'Stay informed about neurological health and warning signs',
    ],
    diet: [
      { icon: 'apple', title: 'Brain-Boosting Foods', desc: 'Walnuts, dark chocolate, blueberries, and green tea enhance cognitive health' },
      { icon: 'droplets', title: 'Stay Hydrated', desc: 'Proper hydration supports brain function — aim for 2-3 liters daily' },
      { icon: 'moon', title: 'Mediterranean Diet', desc: 'Olive oil, fish, whole grains, and vegetables reduce cognitive decline risk' },
      { icon: 'dumbbell', title: 'Regular Exercise', desc: '30 minutes of moderate activity daily improves blood flow to the brain' },
    ],
  },
};

const dietIconMap = {
  apple: Apple,
  droplets: Droplets,
  moon: Moon,
  dumbbell: Dumbbell,
};

function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [showScanner, setShowScanner] = useState(false);
  
  const fileInputRef = useRef(null);

  const handleFileSelect = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile && selectedFile.type.startsWith('image/')) {
      setFile(selectedFile);
      setPreviewUrl(URL.createObjectURL(selectedFile));
      setResult(null);
      setError(null);
      setShowScanner(true);
    } else {
      setError("Please select a valid image file.");
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.currentTarget.classList.add('active');
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.currentTarget.classList.remove('active');
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.currentTarget.classList.remove('active');
    
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile && droppedFile.type.startsWith('image/')) {
      setFile(droppedFile);
      setPreviewUrl(URL.createObjectURL(droppedFile));
      setResult(null);
      setError(null);
      setShowScanner(true);
    } else {
      setError("Please drop a valid image file.");
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://localhost:8000/api/predict', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Analysis failed');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      setError(err.message || 'Failed to connect to the server.');
    } finally {
      setLoading(false);
    }
  };

  const resetState = () => {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    setShowScanner(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const scrollToUpload = () => {
    document.getElementById('upload-section')?.scrollIntoView({ behavior: 'smooth' });
  };

  const isTumorDetected = result && result.predicted_class !== 'No Tumor';
  const guidance = result ? HEALTH_GUIDANCE[result.predicted_class] || null : null;

  return (
    <div className="app-container">
      <header className="header">
        <Brain className="header-icon" size={30} />
        <h1>NeuroScan AI</h1>
      </header>

      <main className="main-content">

        {/* ═══ Hero Section ═══ */}
        {!showScanner && (
          <section className="hero-section">
            <div className="hero-content">
              <div className="hero-badge">
                <Sparkles size={14} />
                AI-Powered Brain Analysis
              </div>
              <h2 className="hero-title">
                Early Detection.<br />
                <span className="hero-highlight">Better Outcomes.</span>
              </h2>
              <p className="hero-subtitle">
                Upload your MRI scan and let our advanced neural network analyze it in seconds.
                Get instant AI-powered diagnosis with confidence scores, specialist recommendations,
                and personalized health guidance.
              </p>
              <div className="hero-actions">
                <button className="btn btn-primary btn-lg" onClick={scrollToUpload}>
                  <ScanLine size={20} /> Start Scan Analysis
                  <ArrowRight size={18} />
                </button>
              </div>

              <div className="hero-stats">
                <div className="hero-stat">
                  <span className="hero-stat-value">98.5%</span>
                  <span className="hero-stat-label">Accuracy Rate</span>
                </div>
                <div className="hero-stat-divider"></div>
                <div className="hero-stat">
                  <span className="hero-stat-value">4</span>
                  <span className="hero-stat-label">Tumor Types</span>
                </div>
                <div className="hero-stat-divider"></div>
                <div className="hero-stat">
                  <span className="hero-stat-value">&lt;5s</span>
                  <span className="hero-stat-label">Analysis Time</span>
                </div>
              </div>
            </div>

            <div className="hero-visual">
              <div className="hero-glow-ring">
                <div className="hero-brain-icon">
                  <Brain size={80} />
                </div>
              </div>
              <div className="hero-floating-badge badge-top-right">
                <ShieldCheck size={16} /> Secure &amp; Private
              </div>
              <div className="hero-floating-badge badge-bottom-left">
                <Zap size={16} /> Real-time Results
              </div>
            </div>
          </section>
        )}

        {/* ═══ Feature Cards (below hero) ═══ */}
        {!showScanner && (
          <section className="features-row">
            <div className="feature-card">
              <div className="feature-icon-wrap peach-bg">
                <ScanLine size={24} />
              </div>
              <h3>MRI Analysis</h3>
              <p>Advanced CNN model trained on thousands of brain MRI scans for accurate classification</p>
            </div>
            <div className="feature-card">
              <div className="feature-icon-wrap green-bg">
                <Stethoscope size={24} />
              </div>
              <h3>Doctor Referrals</h3>
              <p>Get instant specialist and hospital recommendations based on your diagnosis results</p>
            </div>
            <div className="feature-card">
              <div className="feature-icon-wrap pink-bg">
                <Apple size={24} />
              </div>
              <h3>Health Guidance</h3>
              <p>Receive personalized precautions and diet recommendations tailored to your condition</p>
            </div>
          </section>
        )}

        {/* ═══ Upload Section ═══ */}
        {!showScanner && (
          <div className="upload-card" id="upload-section">
            <div 
              className="dropzone"
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <UploadCloud className="dropzone-icon" />
              <div className="dropzone-text">
                <p className="dropzone-title">Upload MRI Scan</p>
                <p className="dropzone-subtitle">Drag and drop or click to browse</p>
              </div>
              <input 
                type="file" 
                ref={fileInputRef} 
                onChange={handleFileSelect} 
                accept="image/*" 
                style={{ display: 'none' }} 
              />
            </div>
            {error && <p style={{ color: '#d97752', marginTop: '1rem', fontWeight: 500 }}>{error}</p>}
          </div>
        )}

        {/* ═══ Analysis Results ═══ */}
        {showScanner && (
          <>
            <div className="results-container">
              <div className="image-preview-container">
                <img src={previewUrl} alt="MRI Scan" className="image-preview" />
              </div>

              <div className="prediction-details">
                {!result && !loading && (
                  <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center', height: '100%', alignItems: 'center', gap: '1.5rem' }}>
                    <p style={{ color: 'var(--text-muted)', fontSize: '1.1rem' }}>Ready to analyze scan.</p>
                    <div style={{ display: 'flex', gap: '1rem' }}>
                       <button className="btn" onClick={resetState}>Cancel</button>
                       <button className="btn btn-primary" onClick={handleAnalyze}>
                         <Activity size={20} /> Analyze Scan
                       </button>
                    </div>
                  </div>
                )}

                {loading && (
                  <div className="loading-container" style={{ justifyContent: 'center', height: '100%' }}>
                    <div className="spinner"></div>
                    <p style={{ color: 'var(--text-muted)', fontWeight: 500 }}>AI is analyzing the scan...</p>
                  </div>
                )}

                {result && (
                  <>
                    <div className="result-header">
                      <p className="result-label">AI Diagnosis</p>
                      <h2 className="result-value">{result.predicted_class}</h2>
                      <div className="confidence-badge">
                        <CheckCircle2 size={16} />
                        {(result.confidence * 100).toFixed(2)}% Confidence
                      </div>
                    </div>

                    <div className="probabilities-list">
                      <p className="result-label" style={{ marginBottom: '-0.25rem' }}>Detailed Probability</p>
                      {Object.entries(result.all_probabilities).map(([className, prob]) => (
                        <div className="prob-item" key={className}>
                          <div className="prob-header">
                            <span className="prob-name" style={{ fontWeight: className === result.predicted_class ? 600 : 400 }}>
                              {className}
                            </span>
                            <span className="prob-value">{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <div className="prob-bar-bg">
                            <div 
                              className="prob-bar-fill" 
                              style={{ 
                                width: `${prob * 100}%`,
                                background: className === result.predicted_class 
                                  ? 'linear-gradient(90deg, var(--peach), var(--primary))' 
                                  : 'rgba(0,0,0,0.08)'
                              }}
                            ></div>
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className="action-buttons">
                      <button className="btn" onClick={resetState}>
                        <RefreshCw size={18} /> New Scan
                      </button>
                    </div>
                  </>
                )}
                {error && result === null && !loading && (
                   <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                      <p style={{ color: '#d97752' }}>{error}</p>
                      <button className="btn" onClick={resetState}>Try Again</button>
                   </div>
                )}
              </div>

              {/* No Tumor Banner */}
              {result && !isTumorDetected && (
                <div className="no-tumor-banner">
                  <Heart size={32} />
                  <div className="no-tumor-text">
                    <h3>Great News! No Tumor Detected</h3>
                    <p>The AI analysis indicates no signs of a brain tumor. Continue regular checkups for ongoing health monitoring.</p>
                  </div>
                </div>
              )}

              {/* Hospital Recommendations — only when tumor IS detected */}
              {result && isTumorDetected && result.recommendations && result.recommendations.length > 0 && (
                <div className="recommendations-section">
                  <h3 className="recommendations-title">
                    <Building2 size={20} />
                    Recommended Specialists &amp; Hospitals
                  </h3>
                  <div className="recommendations-grid">
                    {result.recommendations.map((rec, idx) => (
                      <div className="hospital-card" key={idx}>
                        <div className="hospital-card-header">
                          <div className="hospital-icon-wrapper">
                            <Building2 size={20} />
                          </div>
                          <div>
                            <div className="hospital-name">{rec.hospital_name}</div>
                          </div>
                        </div>

                        <div className="hospital-detail">
                          <User size={14} />
                          <span><strong>{rec.doctor_name}</strong> — {rec.specialty}</span>
                        </div>

                        <div className="hospital-detail">
                          <Phone size={14} />
                          <span>{rec.contact}</span>
                        </div>

                        {rec.address && (
                          <div className="hospital-detail">
                            <MapPin size={14} />
                            <span>{rec.address}</span>
                          </div>
                        )}

                        {rec.email && (
                          <div className="hospital-detail">
                            <Mail size={14} />
                            <span>{rec.email}</span>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* ═══ Precautions & Diet Guidance ═══ */}
            {result && guidance && (
              <div className="guidance-section">
                {/* Precautions */}
                <div className="guidance-card precautions-card">
                  <div className="guidance-card-header">
                    <div className="guidance-icon-wrap caution-bg">
                      <ShieldCheck size={24} />
                    </div>
                    <div>
                      <h3 className="guidance-card-title">Precautions &amp; Care Tips</h3>
                      <p className="guidance-card-subtitle">Important guidelines for {result.predicted_class} patients</p>
                    </div>
                  </div>
                  <ul className="precautions-list">
                    {guidance.precautions.map((item, i) => (
                      <li key={i}>
                        <CheckCircle2 size={16} className="precaution-check" />
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                {/* Diet Suggestions */}
                <div className="guidance-card diet-card">
                  <div className="guidance-card-header">
                    <div className="guidance-icon-wrap diet-bg">
                      <Apple size={24} />
                    </div>
                    <div>
                      <h3 className="guidance-card-title">Diet &amp; Nutrition Suggestions</h3>
                      <p className="guidance-card-subtitle">Recommended dietary adjustments for better recovery</p>
                    </div>
                  </div>
                  <div className="diet-grid">
                    {guidance.diet.map((item, i) => {
                      const IconComponent = dietIconMap[item.icon] || Apple;
                      return (
                        <div className="diet-item" key={i}>
                          <div className="diet-item-icon">
                            <IconComponent size={20} />
                          </div>
                          <div>
                            <h4 className="diet-item-title">{item.title}</h4>
                            <p className="diet-item-desc">{item.desc}</p>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </>
        )}

      </main>

      {/* ═══ Footer ═══ */}
      <footer className="footer">
        <p>⚕️ <strong>Disclaimer:</strong> NeuroScan AI is an assistive tool and does not replace professional medical diagnosis. Always consult a qualified healthcare provider.</p>
      </footer>
    </div>
  );
}

export default App;
