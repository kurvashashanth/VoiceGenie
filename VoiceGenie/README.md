# VoiceGenie 🎙️

An intelligent AI voice assistant combining speech recognition, text-to-speech, and large language models for natural voice-based interaction.

## Features

- **Speech-to-Text (STT)**: Google Speech Recognition / Whisper integration
- **Text-to-Speech (TTS)**: OpenAI TTS and ElevenLabs support
- **LLM Integration**: GPT-4o, GPT-4o-mini, and compatible models
- **Real-time WebSocket**: Streaming chat with audio support
- **Multi-voice Support**: Multiple voice options across providers
- **Conversation Management**: Persistent chat history
- **REST & WebSocket APIs**: Flexible integration options

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Microphone│────▶│    STT      │────▶│    LLM      │
│   / Audio   │     │ (Google/    │     │  (GPT-4o)   │
│   Upload    │     │  Whisper)   │     └─────────────┘
└─────────────┘     └─────────────┘           │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Speaker   │◀────│    TTS      │◀────│  Response   │
│   / Audio   │     │(OpenAI/     │     │  Generation │
│   Stream    │     │ ElevenLabs) │     └─────────────┘
└─────────────┘     └─────────────┘
```

## Installation

```bash
git clone https://github.com/kurvashashanth/VoiceGenie.git
cd VoiceGenie

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

# For PyAudio on Windows:
# pip install pipwin && pipwin install pyaudio

# For Linux:
# sudo apt-get install portaudio19-dev python3-pyaudio

cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Create `.env` file:

```env
OPENAI_API_KEY=your_openai_key
ELEVENLABS_API_KEY=your_elevenlabs_key
```

## Usage

### Start the Server

```bash
python main.py
```

Server runs at `http://localhost:8002`

API Documentation: `http://localhost:8002/docs`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check & features |
| GET | `/api/voices` | List available voices |
| POST | `/api/conversations` | Create conversation |
| GET | `/api/conversations` | List conversations |
| GET | `/api/conversations/{id}` | Get conversation |
| DELETE | `/api/conversations/{id}` | Delete conversation |
| POST | `/api/chat` | Chat with assistant |
| POST | `/api/tts` | Text-to-speech |
| POST | `/api/stt` | Speech-to-text (base64) |
| POST | `/api/stt/upload` | Speech-to-text (file upload) |
| WS | `/ws/{conversation_id}` | WebSocket for real-time |

### Example: Chat with Voice

```bash
curl -X POST http://localhost:8002/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Hello, what is the weather like today?",
    "voice_config": {
      "model": "openai_tts",
      "voice_id": "nova",
      "speed": 1.0
    }
  }'
```

Response:
```json
{
  "conversation_id": "a1b2c3d4",
  "response": "I don't have access to real-time weather data...",
  "audio_base64": "UklGRiQAAABXQVZFZm10..."
}
```

### Example: Text-to-Speech

```bash
curl -X POST http://localhost:8002/api/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello! This is VoiceGenie speaking.",
    "voice_config": {
      "model": "elevenlabs",
      "voice_id": "21m00Tcm4TlvDq8ikWAM"
    }
  }' \
  --output speech.mp3
```

### Example: Speech-to-Text (File Upload)

```bash
curl -X POST http://localhost:8002/api/stt/upload \
  -F "file=@recording.wav" \
  -F "language=en"
```

### Example: WebSocket Real-time Chat

```javascript
const ws = new WebSocket('ws://localhost:8002/ws/conv123');

ws.onopen = () => {
  ws.send(JSON.stringify({
    type: 'chat',
    message: 'Hello VoiceGenie!'
  }));
};

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'assistant_chunk') {
    console.log('Streaming:', data.chunk);
  } else if (data.type === 'assistant_complete') {
    console.log('Complete:', data.message);
    if (data.audio_base64) {
      playAudio(data.audio_base64);
    }
  }
};

function playAudio(base64) {
  const audio = new Audio('data:audio/mp3;base64,' + base64);
  audio.play();
}
```

### Voice Configuration

```json
{
  "model": "openai_tts",  // or "elevenlabs"
  "voice_id": "nova",     // OpenAI: alloy, echo, fable, onyx, nova, shimmer
  "language": "en",
  "speed": 1.0,           // 0.25 to 4.0 (OpenAI)
  "pitch": 1.0
}
```

### Available Voices

**OpenAI TTS**: alloy, echo, fable, onyx, nova, shimmer

**ElevenLabs**: Use `/api/voices` to list available voices (requires API key)

## Project Structure

```
VoiceGenie/
├── main.py              # FastAPI application
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
└── README.md
```

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .

CMD ["python", "main.py"]
```

```bash
docker build -t voicegenie .
docker run -p 8002:8002 --env-file .env voicegenie
```

## Requirements

- Python 3.10+
- PortAudio (for PyAudio)
- API keys for OpenAI and/or ElevenLabs

## Troubleshooting

**PyAudio Installation Issues:**
```bash
# Windows
pip install pipwin && pipwin install pyaudio

# macOS
brew install portaudio && pip install pyaudio

# Linux
sudo apt-get install portaudio19-dev python3-pyaudio
```

**No Audio Output:**
- Check speaker/headphone connection
- Verify TTS provider API key is valid
- Check browser audio permissions (for web clients)

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests
4. Run linting
5. Submit PR

## License

MIT License

## Author

**Kurva Shashanth** - [GitHub](https://github.com/kurvashashanth)

---

*VoiceGenie: Your intelligent voice companion.*