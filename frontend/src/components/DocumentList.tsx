import './DocumentList.css';

interface DocumentItem {
  id: string;
  metadata?: Record<string, string>;
  full_text_length: number;
  text: string;
}

interface DocumentListProps {
  documents: DocumentItem[];
  onDelete: (docId: string) => Promise<void>;
  loading: boolean;
}

function DocumentList({ documents, onDelete, loading }: DocumentListProps) {
  if (documents.length === 0) {
    return (
      <div className="document-list">
        <div className="empty-state">
          <p>📭 No documents uploaded yet</p>
          <p>Go to the Query tab and upload some .txt files to get started</p>
        </div>
      </div>
    );
  }

  return (
    <div className="document-list">
      <h2>Indexed Documents</h2>
      <div className="documents-grid">
        {documents.map((doc) => (
          <div key={doc.id} className="document-card">
            <div className="document-header">
              <h3>📄 {doc.metadata?.filename || 'Untitled'}</h3>
            </div>
            <div className="document-info">
              <p>
                <strong>Size:</strong> {doc.full_text_length} characters
              </p>
              <p className="preview">{doc.text}</p>
            </div>
            <button
              className="delete-button"
              onClick={() => onDelete(doc.id)}
              disabled={loading}
            >
              ✕ Delete
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}

export default DocumentList;
