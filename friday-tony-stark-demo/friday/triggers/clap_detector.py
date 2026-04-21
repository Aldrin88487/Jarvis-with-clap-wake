"""
Clap detection using real-time audio analysis.
Detects sudden loud impulses (claps, snaps) in the audio stream.
"""

import numpy as np
import pyaudio
from collections import deque
from threading import Thread
import logging

logger = logging.getLogger(__name__)

class ClapDetector:
    def __init__(self, 
                 sample_rate=16000,
                 chunk_size=4096,
                 threshold_db=30,
                 min_duration_ms=50,
                 max_duration_ms=300):
        """
        Args:
            sample_rate: Audio sample rate (Hz)
            chunk_size: Number of samples per chunk
            threshold_db: Clap loudness threshold (dB). Higher = harder to trigger
            min_duration_ms: Minimum clap duration (ms)
            max_duration_ms: Maximum clap duration (ms)
        """
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.threshold_db = threshold_db
        self.min_duration_samples = int(min_duration_ms * sample_rate / 1000)
        self.max_duration_samples = int(max_duration_ms * sample_rate / 1000)
        
        self.is_listening = False
        self.clap_detected_callback = None
        self.audio_buffer = deque(maxlen=chunk_size * 5)
        
    def _get_loudness_db(self, audio_chunk):
        """Calculate loudness in dB."""
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        # Avoid log(0)
        if rms < 1e-10:
            return -100
        db = 20 * np.log10(rms)
        return db
    
    def _is_clap(self, audio_data):
        """
        Detect clap by analyzing:
        1. Sudden increase in loudness
        2. Duration matches clap pattern (50-300ms)
        3. Spectral content (high-frequency emphasis)
        """
        if len(audio_data) < self.min_duration_samples:
            return False
        
        # Check loudness threshold
        loudness = self._get_loudness_db(audio_data)
        if loudness < self.threshold_db:
            return False
        
        # Check duration
        if not (self.min_duration_samples <= len(audio_data) <= self.max_duration_samples):
            return False
        
        # Check spectral content (claps have high-frequency content)
        # Simple check: silence at edges, energy in middle
        first_quarter = np.mean(np.abs(audio_data[:len(audio_data)//4]))
        middle_half = np.mean(np.abs(audio_data[len(audio_data)//4:3*len(audio_data)//4]))
        last_quarter = np.mean(np.abs(audio_data[3*len(audio_data)//4:]))
        
        # Clap has lower energy at edges
        if middle_half > (first_quarter * 1.5) and middle_half > (last_quarter * 1.5):
            return True
        
        return False
    
    def start(self, callback=None):
        """
        Start listening for claps.
        
        Args:
            callback: Function to call when clap detected. Called as callback()
        """
        self.is_listening = True
        self.clap_detected_callback = callback
        
        # Start listening thread
        thread = Thread(target=self._listen_loop, daemon=True)
        thread.start()
        logger.info("Clap detector started (threshold: %d dB)", self.threshold_db)
    
    def stop(self):
        """Stop listening for claps."""
        self.is_listening = False
        logger.info("Clap detector stopped")
    
    def _listen_loop(self):
        """Main listening loop."""
        p = pyaudio.PyAudio()
        
        try:
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            
            clap_started = False
            clap_buffer = []
            
            while self.is_listening:
                # Read audio chunk
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                audio_data = np.frombuffer(data, dtype=np.float32)
                
                loudness = self._get_loudness_db(audio_data)
                
                # Check if we're in a potential clap
                if loudness > (self.threshold_db - 5):  # Near threshold
                    if not clap_started:
                        clap_started = True
                        clap_buffer = []
                    clap_buffer.extend(audio_data)
                else:
                    # Silence detected
                    if clap_started and clap_buffer:
                        # Check if buffered audio is a clap
                        if self._is_clap(np.array(clap_buffer)):
                            logger.info("🤲 Clap detected!")
                            if self.clap_detected_callback:
                                self.clap_detected_callback()
                        clap_started = False
                        clap_buffer = []
        
        except Exception as e:
            logger.error("Clap detector error: %s", e)
        
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()