import React, { useState } from 'react';
import './DocumentUpload.css';

interface DocumentUploadProps {
  onUpload: (file: File) => Promise<any>;
  loading: boolean;
}

function DocumentUpload({ onUpload, loading }: DocumentUploadProps) {
  const [dragging, setDragging] = useState(false);
  const [uploadMessage, setUploadMessage] = useState('');
  const [uploadError, setUploadError] = useState('');

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(true);
  };

  const handleDragLeave = () => {
    setDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleFile(files[0]);
    }
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  };

  const handleFile = async (file: File) => {
    if (!file.name.endsWith('.txt')) {
      setUploadError('Please upload a .txt file');
      return;
    }

    try {
      setUploadError('');
      setUploadMessage('Uploading...');
      const result = await onUpload(file);
      setUploadMessage(`✓ ${result.filename} uploaded successfully`);
      setTimeout(() => setUploadMessage(''), 3000);
    } catch (err: any) {
      setUploadError(err.response?.data?.detail || 'Upload failed');
    }
  };

  return (
    <div className="document-upload">
      <h2>Upload Document</h2>
      <div
        className={`upload-area ${dragging ? 'dragging' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <div className="upload-content">
          <p>📄 Drag and drop a .txt file here</p>
          <p className="or">or</p>
          <label className="file-input-label">
            <input
              type="file"
              accept=".txt"
              onChange={handleFileInput}
              disabled={loading}
            />
            <span className="button">Select File</span>
          </label>
        </div>
      </div>
      {uploadMessage && <div className="upload-success">{uploadMessage}</div>}
      {uploadError && <div className="upload-error">{uploadError}</div>}
    </div>
  );
}

export default DocumentUpload;
