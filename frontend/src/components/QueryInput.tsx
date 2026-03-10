import React, { useState } from 'react';
import './QueryInput.css';

interface QueryInputProps {
  onQuery: (query: string) => Promise<void>;
  loading: boolean;
}

function QueryInput({ onQuery, loading }: QueryInputProps) {
  const [query, setQuery] = useState('');

  const handleSubmit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (query.trim()) {
      onQuery(query);
      setQuery('');
    }
  };

  return (
    <div className="query-input">
      <h2>Ask a Question</h2>
      <form onSubmit={handleSubmit}>
        <div className="input-group">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask something about your documents..."
            disabled={loading}
            className="input-field"
          />
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="submit-button"
          >
            {loading ? '⏳ Thinking...' : '🔍 Ask'}
          </button>
        </div>
      </form>
      <p className="hint">Upload documents first, then ask questions about them</p>
    </div>
  );
}

export default QueryInput;
