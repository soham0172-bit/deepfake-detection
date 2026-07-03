import React, { useState, useCallback, useRef } from "react";
import axios from "axios";
import "./App.css";

const API_BASE_URL = process.env.REACT_APP_API_URL || "http://localhost:5000";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileSelection = useCallback((file) => {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setErrorMessage("Please select a valid image file (PNG, JPG, WEBP).");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setErrorMessage("File size exceeds 10MB limit.");
      return;
    }

    setErrorMessage(null);
    setResult(null);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  }, []);

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files[0];
    handleFileSelection(file);
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => setIsDragging(false);

  const handleBrowseClick = () => fileInputRef.current.click();

  const handleFileInputChange = (event) => {
    handleFileSelection(event.target.files[0]);
  };

  const analyzeImage = async () => {
    if (!selectedFile) {
      setErrorMessage("Please upload an image before analyzing.");
      return;
    }

    setIsLoading(true);
    setErrorMessage(null);
    setResult(null);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await axios.post(`${API_BASE_URL}/predict`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 30000,
      });

      if (response.data.success) {
        setResult(response.data);
      } else {
        setErrorMessage(response.data.error || "Prediction failed.");
      }
    } catch (error) {
      if (error.response) {
        setErrorMessage(error.response.data.error || "Server returned an error.");
      } else if (error.request) {
        setErrorMessage("Cannot reach the backend server. Is it running on port 5000?");
      } else {
        setErrorMessage(error.message);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const resetState = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setErrorMessage(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const isDeepfake = result?.predicted_label === "Deepfake";

  return (
    <div className="app-page">
      <div className="app-container">
        <header className="app-header">
          <h1>Deepfake Image Detection</h1>
          <p>ResNet50 transfer-learning pipeline for image authenticity analysis</p>
        </header>

        <div
          className={`dropzone ${isDragging ? "dropzone-active" : ""}`}
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onClick={handleBrowseClick}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleFileInputChange}
            style={{ display: "none" }}
          />
          {previewUrl ? (
            <img src={previewUrl} alt="Selected preview" className="preview-image" />
          ) : (
            <div className="dropzone-placeholder">
              <div className="upload-icon">⬆</div>
              <p className="dropzone-title">Drag & drop an image here</p>
              <p className="dropzone-subtitle">or click to browse (PNG, JPG, WEBP — max 10MB)</p>
            </div>
          )}
        </div>

        {errorMessage && <div className="error-banner">{errorMessage}</div>}

        <div className="actions-row">
          <button
            className="primary-button"
            onClick={analyzeImage}
            disabled={!selectedFile || isLoading}
          >
            {isLoading ? (
              <span className="spinner-content">
                <span className="spinner" />
                Analyzing...
              </span>
            ) : (
              "Analyze Image"
            )}
          </button>

          {(selectedFile || result) && (
            <button className="secondary-button" onClick={resetState}>
              Reset
            </button>
          )}
        </div>

        {result && (
          <div className="result-card">
            <div className="result-header">
              <h2>
                Prediction:{" "}
                <span className={isDeepfake ? "label-fake" : "label-real"}>
                  {result.predicted_label}
                </span>
              </h2>
              <p className="result-filename">{result.filename}</p>
            </div>

            <ConfidenceMeter label="Real" value={result.real_confidence} colorClass="meter-real" />
            <ConfidenceMeter label="Deepfake" value={result.deepfake_confidence} colorClass="meter-fake" />

            {!result.model_weights_loaded && (
              <p className="model-notice">
                Note: running on base backbone weights. Fine-tuned weights not yet loaded.
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function ConfidenceMeter({ label, value, colorClass }) {
  return (
    <div className="meter-row">
      <div className="meter-label-row">
        <span>{label}</span>
        <span>{value}%</span>
      </div>
      <div className="meter-track">
        <div className={`meter-fill ${colorClass}`} style={{ width: `${value}%` }} />
      </div>
    </div>
  );
}

export default App;