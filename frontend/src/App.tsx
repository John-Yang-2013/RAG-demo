import { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';
import DocumentUpload from './components/DocumentUpload';
import QueryInput from './components/QueryInput';
import DocumentList from './components/DocumentList';
import QueryResult from './components/QueryResult';

interface Document {
  id: string;
  metadata?: Record<string, string>;
  full_text_length: number;
  text: string;
}

interface QueryResultData {
  query: string;
  answer: string;
  sources: Array<{
    doc_id: string;
    filename: string;
    similarity: number;
    preview: string;
  }>;
  error?: string;
}

type TabType = 'query' | 'documents';

function App() {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<QueryResultData | null>(null);
  const [activeTab, setActiveTab] = useState<TabType>('query');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadDocuments();
  }, []);

  const loadDocuments = async () => {
    try {
      const response = await axios.get('/api/documents');
      setDocuments(response.data.documents);
      setError(null);
    } catch (err) {
      setError('Failed to load documents');
      console.error(err);
    }
  };

  const handleUpload = async (file: File) => {
    try {
      setLoading(true);
      const formData = new FormData();
      formData.append('file', file);

      const response = await axios.post('/api/upload', formData);
      // Do NOT set Content-Type manually — axios must generate the multipart boundary

      setError(null);
      await loadDocuments();
      return response.data;
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Upload failed');
      throw err;
    } finally {
      setLoading(false);
    }
  };

  const handleQuery = async (query: string) => {
    try {
      setLoading(true);
      const response = await axios.post('/api/query', { query });
      setResult(response.data);
      setError(null);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Query failed');
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (docId: string) => {
    try {
      setLoading(true);
      await axios.delete(`/api/documents/${docId}`);
      setError(null);
      await loadDocuments();
    } catch (err) {
      setError('Failed to delete document');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <h1>🤖 RAG Demo</h1>
        <p>Retrieval-Augmented Generation with Local LLM</p>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <div className="container">
        <nav className="tabs">
          <button
            className={`tab ${activeTab === 'query' ? 'active' : ''}`}
            onClick={() => setActiveTab('query')}
          >
            Query
          </button>
          <button
            className={`tab ${activeTab === 'documents' ? 'active' : ''}`}
            onClick={() => setActiveTab('documents')}
          >
            Documents ({documents.length})
          </button>
        </nav>

        {activeTab === 'query' ? (
          <div className="query-section">
            <DocumentUpload onUpload={handleUpload} loading={loading} />
            <QueryInput onQuery={handleQuery} loading={loading} />
            {result && <QueryResult result={result} />}
          </div>
        ) : (
          <DocumentList documents={documents} onDelete={handleDelete} loading={loading} />
        )}
      </div>
    </div>
  );
}

export default App;
