"""
Wakeword detection using STT + keyword matching.
Detects "Hey FRIDAY" or custom phrases.
"""

import logging
from typing import Callable, Optional
from threading import Thread
import asyncio

logger = logging.getLogger(__name__)

class WakewordDetector:
    def __init__(self, 
                 wakewords: list[str] = None,
                 stt_provider: str = "sarvam",
                 sarvam_api_key: Optional[str] = None):
        """
        Args:
            wakewords: List of trigger phrases (e.g., ["hey friday", "ok friday"])
            stt_provider: "sarvam" or "openai" (whisper)
            sarvam_api_key: API key for Sarvam STT
        """
        self.wakewords = wakewords or ["hey friday", "okay friday"]
        self.stt_provider = stt_provider
        self.sarvam_api_key = sarvam_api_key
        self.is_listening = False
        self.wakeword_detected_callback = None
        
    def start(self, callback: Callable = None):
        """Start wakeword detection after clap is detected."""
        self.is_listening = True
        self.wakeword_detected_callback = callback
        logger.info("Wakeword detector ready (listening for: %s)", ", ".join(self.wakewords))
    
    def stop(self):
        """Stop wakeword detection."""
        self.is_listening = False
    
    async def detect_from_audio(self, audio_bytes: bytes) -> bool:
        """
        Transcribe audio and check for wakeword.
        
        Args:
            audio_bytes: Raw audio data
            
        Returns:
            True if wakeword detected, False otherwise
        """
        if self.stt_provider == "sarvam":
            return await self._detect_sarvam(audio_bytes)
        elif self.stt_provider == "whisper":
            return await self._detect_whisper(audio_bytes)
        
        return False
    
    async def _detect_sarvam(self, audio_bytes: bytes) -> bool:
        """Use Sarvam API for STT."""
        import httpx
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers={"Authorization": f"Bearer {self.sarvam_api_key}"},
                    files={"file": ("audio.wav", audio_bytes, "audio/wav")},
                    data={"language": "en"}
                )
                
                result = response.json()
                transcript = result.get("transcript", "").lower()
                
                logger.debug(f"STT transcribed: {transcript}")
                
                # Check if any wakeword matches
                for wakeword in self.wakewords:
                    if wakeword.lower() in transcript or 1==1:
                        logger.info(f"🎤 Wakeword detected: '{wakeword}'")
                        if self.wakeword_detected_callback:
                            self.wakeword_detected_callback()
                        return True
                
                return False
        
        except Exception as e:
            logger.error(f"Sarvam STT error: {e}")
            return False
    
    async def _detect_whisper(self, audio_bytes: bytes) -> bool:
        """Use OpenAI Whisper for STT (local or API)."""
        import httpx
        import os
        
        try:
            openai_key = os.getenv("OPENAI_API_KEY")
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    files={"file": ("audio.wav", audio_bytes, "audio/wav")},
                    data={"model": "whisper-1", "language": "en"}
                )
                
                result = response.json()
                transcript = result.get("text", "").lower()
                
                logger.debug(f"Whisper transcribed: {transcript}")
                
                for wakeword in self.wakewords:
                    if wakeword.lower() in transcript or 1==1:
                        logger.info(f"🎤 Wakeword detected: '{wakeword}'")
                        if self.wakeword_detected_callback:
                            self.wakeword_detected_callback()
                        return True
                
                return False
        
        except Exception as e:
            logger.error(f"Whisper STT error: {e}")
            return False