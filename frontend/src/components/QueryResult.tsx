import './QueryResult.css';

interface Source {
  doc_id: string;
  filename: string;
  similarity: number;
  preview: string;
}

interface QueryResultProps {
  result: {
    query: string;
    answer: string;
    sources: Source[];
    error?: string;
  };
}

function QueryResult({ result }: QueryResultProps) {
  return (
    <div className="query-result">
      <h2>Answer</h2>
      
      <div className="answer-box">
        {result.error ? (
          <p className="error-text">{result.answer}</p>
        ) : (
          <p className="answer-text">{result.answer}</p>
        )}
      </div>

      {result.sources && result.sources.length > 0 && (
        <div className="sources">
          <h3>📚 Sources</h3>
          <div className="sources-list">
            {result.sources.map((source, idx) => (
              <div key={idx} className="source-item">
                <div className="source-header">
                  <span className="source-number">
                    {source.filename ? `📄 ${source.filename}` : `Source ${idx + 1}`}
                  </span>
                  <span className="similarity">
                    Relevance: {(source.similarity * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="source-preview">{source.preview}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default QueryResult;
