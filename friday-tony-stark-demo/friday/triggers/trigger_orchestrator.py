"""
Orchestrates clap detection + wakeword detection.
Listens for clap → listens for wakeword → activates agent.
"""

import logging
import asyncio
from threading import Thread
import pyaudio
import numpy as np
from .clap_detector import ClapDetector
from .wakeword_detector import WakewordDetector

logger = logging.getLogger(__name__)

class TriggerOrchestrator:
    def __init__(self, 
                 sarvam_api_key: str = None,
                 clap_threshold_db: int = 60,
                 wakeword_timeout_ms: int = 3000):
        """
        Args:
            sarvam_api_key: API key for Sarvam STT
            clap_threshold_db: Clap loudness threshold (higher = harder to trigger)
            wakeword_timeout_ms: How long to listen for wakeword after clap (ms)
        """
        self.clap_detector = ClapDetector(threshold_db=clap_threshold_db)
        self.wakeword_detector = WakewordDetector(sarvam_api_key=sarvam_api_key)
        self.wakeword_timeout_ms = wakeword_timeout_ms
        
        self.is_active = False
        self.on_activation = None  # Callback when fully activated
        
    def start(self, activation_callback=None):
        """
        Start listening for clap + wakeword combo.
        
        Args:
            activation_callback: Function to call when activated. Called as callback()
        """
        self.is_active = True
        self.on_activation = activation_callback
        
        # Start clap detector
        self.clap_detector.start(callback=self._on_clap_detected)
        logger.info("🚀 Trigger orchestrator started (clap + wakeword)")
    
    def stop(self):
        """Stop listening."""
        self.is_active = False
        self.clap_detector.stop()
        self.wakeword_detector.stop()
    
    def _on_clap_detected(self):
        """Called when clap is detected. Start listening for wakeword."""
        logger.info("📍 Clap detected! Listening for wakeword (3 seconds)...")
        
        # Listen for wakeword for next N milliseconds
        Thread(
            target=self._listen_for_wakeword,
            daemon=True
        ).start()
    
    def _listen_for_wakeword(self):
        """
        Listen to microphone for wakeword after clap.
        Timeout after wakeword_timeout_ms.
        """
        p = pyaudio.PyAudio()
        sample_rate = 16000
        chunk_size = 1024
        
        try:
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=sample_rate,
                input=True,
                frames_per_buffer=chunk_size
            )
            
            # Listen for up to timeout duration
            num_chunks = (sample_rate // chunk_size) * (self.wakeword_timeout_ms // 1000)
            audio_data = []
            
            for _ in range(int(num_chunks)):
                data = stream.read(chunk_size, exception_on_overflow=False)
                audio_data.append(np.frombuffer(data, dtype=np.float32))
            
            stream.stop_stream()
            stream.close()
            
            # Combine audio chunks and convert to bytes
            full_audio = np.concatenate(audio_data)
            audio_bytes = (full_audio * 32767).astype(np.int16).tobytes()
            
            # Run wakeword detection asynchronously
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = loop.run_until_complete(
                self.wakeword_detector.detect_from_audio(audio_bytes)
            )
            loop.close()
            
            if result and self.on_activation:
                logger.info("✅ Activation complete! Calling agent...")
                self.on_activation()
            else:
                logger.info("❌ Wakeword not detected. Waiting for next clap...")
        
        except Exception as e:
            logger.error(f"Wakeword listening error: {e}")
        
        finally:
            p.terminate()