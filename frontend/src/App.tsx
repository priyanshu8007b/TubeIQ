import { useState, useRef, useEffect } from 'react'
import './App.css'

interface Source {
  timestamp: string
  start: number
  text: string
  similarity: number
}

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  sources?: Source[]
  confidence?: { score: number; label: string }
}

interface HealthStatus {
  status: string
  chunks_in_db: number
  processing: {
    status: string
    message: string
  }
}

const API = 'http://localhost:8000'

function SourceCard({ source }: { source: Source }) {
  return (
    <div className="source-card">
      <span className="source-timestamp">⏱ {source.timestamp}</span>
      <span className="source-similarity">
        {Math.round(source.similarity * 100)}% match
      </span>
      <p className="source-text">{source.text}</p>
    </div>
  )
}

function ChatBubble({ message }: { message: ChatMessage }) {
  const [showSources, setShowSources] = useState(false)

  const confidenceColor = {
    high: '#10b981',
    medium: '#f59e0b',
    low: '#ef4444',
  }[message.confidence?.label || ''] || '#6b7280'

  return (
    <div className={`bubble-wrapper ${message.role}`}>
      <div className={`bubble ${message.role}`}>
        <p className="bubble-content">{message.content}</p>

        {message.confidence && (
          <div
            className="confidence-badge"
            style={{ borderColor: confidenceColor, color: confidenceColor }}
          >
            <span
              className="confidence-dot"
              style={{ background: confidenceColor }}
            />
            <span>
              Confidence: {message.confidence.label.toUpperCase()} (
              {Math.round(message.confidence.score * 100)}%)
            </span>
          </div>
        )}

        {message.sources && message.sources.length > 0 && (
          <div className="sources-section">
            <button
              className="sources-toggle"
              onClick={() => setShowSources(!showSources)}
            >
              📌 {message.sources.length} source{message.sources.length > 1 ? 's' : ''}{' '}
              {showSources ? '▲' : '▼'}
            </button>

            {showSources && (
              <div className="sources-list">
                {message.sources.map((s, i) => (
                  <SourceCard key={i} source={s} />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function StatusBadge({ status }: { status: HealthStatus | null }) {
  if (!status) return null

  const { processing, chunks_in_db } = status

  const color = {
    idle: '#6b7280',
    processing: '#f59e0b',
    complete: '#10b981',
    error: '#ef4444',
  }[processing.status] || '#6b7280'

  return (
    <div className="status-badge" style={{ borderColor: color }}>
      <span className="status-dot" style={{ background: color }} />
      <span>
        {processing.status === 'complete' || chunks_in_db > 0
          ? `✅ ${chunks_in_db} chunks indexed`
          : processing.message || 'No video loaded'}
      </span>
    </div>
  )
}

export default function App() {
  const [url, setUrl] = useState('')
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isProcessing, setIsProcessing] = useState(false)
  const [isAsking, setIsAsking] = useState(false)
  const [health, setHealth] = useState<HealthStatus | null>(null)
  const [error, setError] = useState('')

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    fetchHealth()
  }, [])

  const fetchHealth = async () => {
    try {
      const res = await fetch(`${API}/health`)
      const data = await res.json()
      setHealth(data)
      return data
    } catch {
      setError('Cannot reach API. Is the backend running?')
      return null
    }
  }

  const startPolling = () => {
    if (pollRef.current) clearInterval(pollRef.current)

    pollRef.current = setInterval(async () => {
      const data = await fetchHealth()
      if (data?.processing.status === 'complete' || data?.processing.status === 'error') {
        clearInterval(pollRef.current!)
        setIsProcessing(false)

        if (data.processing.status === 'error') {
          setError(`Processing failed: ${data.processing.message}`)
        }
      }
    }, 2000)
  }

  const handleProcess = async () => {
    if (!url.trim()) return
    setError('')
    setIsProcessing(true)
    setMessages([])

    try {
      const res = await fetch(`${API}/process`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: url.trim() }),
      })

      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Failed to start processing')
      }

      startPolling()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
      setIsProcessing(false)
    }
  }

  const handleAsk = async () => {
    if (!question.trim() || isAsking) return
    setError('')

    const userQuestion = question.trim()
    setQuestion('')
    setIsAsking(true)

    setMessages(prev => [...prev, { role: 'user', content: userQuestion }])
    setMessages(prev => [...prev, { role: 'assistant', content: '', sources: [] }])

    try {
      const res = await fetch(`${API}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: userQuestion, n_results: 5 }),
      })

      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Failed to get answer')
      }

      const reader = res.body!.getReader()
      const decoder = new TextDecoder()
      let sources: Source[] = []

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        const text = decoder.decode(value)
        const lines = text.split('\n').filter(l => l.startsWith('data: '))

        for (const line of lines) {
          try {
            const data = JSON.parse(line.slice(6))

            if (data.type === 'sources') {
              sources = data.sources
              setMessages(prev => {
                const updated = [...prev]
                updated[updated.length - 1] = {
                  ...updated[updated.length - 1],
                  sources,
                }
                return updated
              })
            } else if (data.type === 'token') {
              setMessages(prev => {
                const updated = [...prev]
                updated[updated.length - 1] = {
                  ...updated[updated.length - 1],
                  content: updated[updated.length - 1].content + data.content,
                }
                return updated
              })
            } else if (data.type === 'confidence') {
              setMessages(prev => {
                const updated = [...prev]
                updated[updated.length - 1] = {
                  ...updated[updated.length - 1],
                  confidence: { score: data.score, label: data.label },
                }
                return updated
              })
            } else if (data.type === 'error') {
              throw new Error(data.message)
            }
          } catch {
            // skip malformed lines
          }
        }
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
      setMessages(prev => prev.slice(0, -1))
    } finally {
      setIsAsking(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleAsk()
    }
  }

  const canAsk = (health?.processing.status === 'complete' || (health?.chunks_in_db ?? 0) > 0) && !isAsking && !isProcessing

  return (
    <div className="app">
      <header className="header">
        <div className="header-content">
          <h1>🧠 TubeIQ</h1>
	  <p>AI Q&A for any YouTube video</p>
        </div>
        <StatusBadge status={health} />
      </header>

      <div className="url-section">
        <div className="url-input-group">
          <input
            type="url"
            value={url}
            onChange={e => setUrl(e.target.value)}
            placeholder="https://youtube.com/watch?v=..."
            className="url-input"
            disabled={isProcessing}
            onKeyDown={e => e.key === 'Enter' && handleProcess()}
          />
          <button
            onClick={handleProcess}
            disabled={isProcessing || !url.trim()}
            className="btn btn-primary"
          >
            {isProcessing ? (
              <>
                <span className="spinner" /> Processing...
              </>
            ) : (
              '⚡ Process Video'
            )}
          </button>
        </div>

        {error && (
          <div className="error-banner">
            ⚠️ {error}
            <button onClick={() => setError('')}>✕</button>
          </div>
        )}
      </div>

      <div className="chat-area">
        {messages.length === 0 && canAsk && (
          <div className="empty-state">
            <p>💬 Video indexed! Ask me anything:</p>
            <div className="suggestions">
              {[
                "What is the main topic?",
                "Summarize the key points",
                "What examples are given?",
              ].map(s => (
                <button
                  key={s}
                  className="suggestion-chip"
                  onClick={() => setQuestion(s)}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.length === 0 && !canAsk && (
          <div className="empty-state">
            <p>🎯 Paste a YouTube URL above and click Process Video</p>
            <p className="empty-state-sub">
              Supports any public YouTube video. 10-min videos take ~30 seconds to process.
            </p>
          </div>
        )}

        {messages.map((msg, i) => (
          <ChatBubble key={i} message={msg} />
        ))}

        {isAsking && messages[messages.length - 1]?.content === '' && (
          <div className="typing-indicator">
            <span /><span /><span />
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      <div className="input-section">
        <textarea
          value={question}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            canAsk
              ? "Ask anything about the video... (Enter to send)"
              : "Process a video first to enable Q&A"
          }
          disabled={!canAsk}
          className="question-input"
          rows={2}
        />
        <button
          onClick={handleAsk}
          disabled={!canAsk || !question.trim()}
          className="btn btn-success"
        >
          {isAsking ? <span className="spinner" /> : '➤ Ask'}
        </button>
      </div>
    </div>
  )
}