

Architecture
+ cascaded (STT → LLM → TTS)
+ speech-to-speech / realtime models
+ half-cascade (audio in, text out)
+ streaming everywhere (partial results)
+ orchestration frameworks (Pipecat, LiveKit Agents, Vapi)

Transport / Telephony
+ WebRTC vs WebSocket
+ SIP / PSTN, Twilio
+ codecs (Opus, μ-law 8kHz), sample rates
+ jitter buffer, packet loss
+ DTMF input
+ call transfer, voicemail detection (AMD)

Audio Processing
- background noise
+ VAD (Silero, WebRTC VAD)
+ echo cancellation (AEC)
+ noise suppression (Krisp, RNNoise)
+ speaker diarization / main-speaker isolation
+ far-field, crosstalk

STT
- pronunciation issue
- interruption
- context / keyword boosting (AssemblyAI, Deepgram)
- end-of-turn built in
+ streaming vs batch, partial vs final transcripts
+ accents, code-switching (Hinglish, Tanglish)
+ numbers, emails, names, spelling (alphanumeric capture)
+ WER and confidence scores
+ custom vocabulary / fine-tuning
+ agent-specific STT models
+ running multiple STT models in parallel
+ streaming transcription inside S2S models


Turn Taking
- text based
- audio based
- silence based
- slow network affects transcript speed
- decision model
+ semantic end-of-turn models
+ backchannels ("mm-hmm", "okay")
+ dynamic silence timeout per question type
+ user pauses mid-thought (thinking pauses)
+ agent speaking first vs user first
+ fused acoustic + semantic EOT models
+ STT with built-in EOT (Flux-style)
+ preemptive generation (start LLM before turn ends)
+ hard cases: phone numbers, digits, one-word turns
+ silence backstop / fallback timeout
+ instruction-following turn-taking ("wait till I finish")

Interruption
- no. of words
- adaptive interruption
+ false barge-in (cough, "yeah", noise)
+ truncating LLM context to what was actually spoken
+ resume vs restart after interruption
+ non-interruptible segments (disclaimers)
+ post-interruption recovery in workflows
+ background voice cancellation (TV, other people)
+ false-trigger rate under background speech


Latency
- filler words
+ latency budget (voice-to-voice < 800ms)
+ TTFB per component (STT, LLM TTFT, TTS TTFA)
+ speculative / early LLM call on partial transcript
+ region co-location, edge deployment
+ pre-generated / cached audio for common replies
+ parallel tool calls

LLM
- speed
- prefix cache
+ voice-specific prompting (short, no markdown, spoken style)
+ tool / function calling mid-call
+ RAG for knowledge
+ conversation state / flows (state machine vs free)
+ guardrails, hallucination control
+ small vs large model routing
+ multilingual handling

TTS
- emotion
- interruption
- improve quality
+ streaming TTS, sentence chunking
+ text normalization (numbers, dates, currency)
+ pronunciation dictionaries, SSML
+ voice cloning, consistency
+ speaking rate, prosody control
+ word-level timestamps (for interruption tracking)

Conversation Design
+ persona, tone
+ greeting / closing
+ error recovery ("sorry, could you repeat")
+ confirmation of critical info
+ handling silence / no-response
+ escalation to human

Evaluation & Testing
+ simulated callers (agent-vs-agent testing)
+ metrics: latency, WER, task success, interruption rate
+ call recording, transcript review
+ LLM-as-judge on calls
+ A/B testing prompts and voices

Observability
+ per-turn latency tracing
+ call analytics, drop-off points
+ logging audio + transcript alignment

Scale & Cost
+ concurrency, GPU vs API
+ cost per minute breakdown
+ self-hosted vs vendor
+ rate limits, fallbacks between providers

Safety & Compliance
+ PII redaction in transcripts
+ consent / call recording laws
+ AI disclosure
+ prompt injection via voice
+ voice cloning misuse

Full-Duplex Models (biggest 2026 shift)
+ listen and speak at the same time (no strict turns)
+ overlap handling, backchannel generation by model
+ tool calling inside full-duplex models
+ frontend/backend split (fast talker + slow thinker)
+ thinker-talker architecture
+ long-session degradation
+ persona / voice consistency in duplex models

Reasoning in Voice
+ "modality gap" (model is smarter in text than in voice)
+ thinking/reasoning voice models vs fast models
+ latent reasoning while user is still speaking
+ talking while thinking (narrating progress)

Async Agents
+ async function calling (keep talking while tool runs)
+ delegating long tasks to background agents
+ voice agent that controls a computer / coding agents
+ MCP for voice agents, agent-to-agent (A2A)
+ multi-agent orchestration (agent teams per call)

Multi-party
+ more than one human on the call
+ addressee detection (is the user talking to me?)

Memory
+ cross-call memory, recognizing returning callers
+ memory orchestration for voice

Benchmarks (new chapter)
+ τ-Voice, Full-Duplex-Bench v1–v3, EVA-Bench
+ VoiceAgentBench, MP-Bench (multiparty)
+ Speech Agent Arena (blind preference)
+ interruption recovery benchmarks

Ops / Production
+ graph-based call debugging
+ voice agent QA and reliability platforms
+ HD audio detection on calls

Regulation
+ EU AI Act Art. 50 audible AI disclosure
+ voice trademarks / likeness rights
+ AI robocall rules (FCC)
+ Indic / low-resource language deployments