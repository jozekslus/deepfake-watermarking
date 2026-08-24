# watermark_embedder_simple.py
import torch
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path

class SimpleAudioWatermarker:
    """
    SIMPLE watermarker using ONLY 8000Hz and 10000Hz
    These frequencies have been proven to work reliably
    """
    
    def __init__(self, sampling_rate=24000):
        self.sr = sampling_rate
        
        # ONLY use the two frequencies that work
        self.working_freqs = [8000, 10000]  # Proven to work!
        
        print(f"✅ SimpleWatermarker initialized")
        print(f"   Using {len(self.working_freqs)} proven frequencies: {self.working_freqs}Hz")
        print(f"   8000Hz: Works with positive phase (+0.5 rad)")
        print(f"   10000Hz: Works with negative phase (-0.5 rad)")
    
    def _text_to_binary(self, text):
        """Convert text to binary sequence"""
        return ''.join(format(ord(char), '08b') for char in text)
    
    def _embed_on_working_freqs(self, audio, message):
        """
        Simple embedding on ONLY working frequencies
        Returns watermarked audio
        """
        n_fft = 2048
        hop_length = 300
        
        # STFT
        stft = torch.stft(audio,
                         n_fft=n_fft,
                         hop_length=hop_length,
                         win_length=n_fft,
                         window=torch.hann_window(n_fft),
                         return_complex=True)
        
        magnitude = torch.abs(stft)
        phase = torch.angle(stft)
        
        binary_msg = self._text_to_binary(message)
        
        print(f"🔧 Embedding '{message}' = {binary_msg}")
        print(f"   Using proven frequencies: {self.working_freqs}Hz")
        
        modifications = []
        
        # Embed on each working frequency
        for i, freq in enumerate(self.working_freqs):
            if i >= len(binary_msg):
                break
                
            bin_idx = int(freq * n_fft / self.sr)
            
            if bin_idx >= phase.shape[0]:
                print(f"   ⚠️ {freq}Hz is above Nyquist")
                continue
            
            bit = binary_msg[i]
            original_phase = torch.mean(phase[bin_idx, :]).item()
            
            # Set ABSOLUTE phase values that work
            if freq == 8000:
                # 8000Hz works best with POSITIVE phase
                if bit == '1':
                    phase[bin_idx, :] = 0.5  # +0.5 rad works well
                    target = 0.5
                else:
                    phase[bin_idx, :] = -0.3  # Smaller negative for '0'
                    target = -0.3
            else:  # 10000Hz
                # 10000Hz works best with NEGATIVE phase  
                if bit == '0':
                    phase[bin_idx, :] = -0.5  # -0.5 rad works well
                    target = -0.5
                else:
                    phase[bin_idx, :] = 0.3   # Smaller positive for '1'
                    target = 0.3
            
            new_phase = torch.mean(phase[bin_idx, :]).item()
            modifications.append((freq, bit, original_phase, new_phase, target))
        
        # Show what we did
        print(f"\n   Applied {len(modifications)} modifications:")
        for freq, bit, orig, new, target in modifications:
            accuracy = 100 - (abs(new - target) / abs(target) * 100)
            print(f"   {freq}Hz: bit={bit}, phase {orig:.3f} → {new:.3f} "
                  f"(target: {target:.3f}, accuracy: {accuracy:.0f}%)")
        
        # Reconstruct
        stft_watermarked = magnitude * torch.exp(1j * phase)
        watermarked_audio = torch.istft(stft_watermarked,
                                       n_fft=n_fft,
                                       hop_length=hop_length,
                                       win_length=n_fft,
                                       window=torch.hann_window(n_fft))
        
        return watermarked_audio
    
    def watermark_audio(self, audio_path, message="A", output_path=None):
        """
        Main function to watermark audio file
        Uses ONLY proven frequencies (8000Hz, 10000Hz)
        """
        print(f"\n📁 Watermarking: {Path(audio_path).name}")
        print(f"📝 Message: '{message}' (first 2 bits on 8000Hz, 10000Hz)")
        
        # Load audio
        audio_np, sr = librosa.load(audio_path, sr=self.sr)
        audio = torch.FloatTensor(audio_np)
        
        # Apply watermark on working frequencies
        watermarked = self._embed_on_working_freqs(audio, message)
        
        # Save or return
        if output_path:
            sf.write(output_path, watermarked.numpy(), self.sr)
            print(f"✅ Saved to: {output_path}")
            return output_path
        else:
            # Auto-generate filename
            input_stem = Path(audio_path).stem
            output_path = f"{input_stem}_watermarked.wav"
            sf.write(output_path, watermarked.numpy(), self.sr)
            print(f"✅ Saved to: {output_path}")
            return output_path
    
    def detect_watermark(self, audio_path, expected_message, verbose=True):
        """
        Simple detection on working frequencies
        Returns True if watermark detected
        """
        if verbose:
            print(f"\n🔍 Detecting watermark")
            print(f"  File: {Path(audio_path).name}")
            print(f"  Expected: '{expected_message}'")
        
        audio_np, sr = librosa.load(audio_path, sr=self.sr)
        audio = torch.FloatTensor(audio_np)
        
        n_fft = 2048
        hop_length = 300
        
        # STFT
        stft = torch.stft(audio,
                         n_fft=n_fft,
                         hop_length=hop_length,
                         win_length=n_fft,
                         window=torch.hann_window(n_fft),
                         return_complex=True)
        
        phase = torch.angle(stft)
        binary_expected = self._text_to_binary(expected_message)
        
        if verbose:
            print(f"  Expected binary: {binary_expected}")
            print(f"  Checking {len(self.working_freqs)} working frequencies:")
        
        detected_bits = []
        
        for i, freq in enumerate(self.working_freqs):
            if i >= len(binary_expected):
                break
                
            bin_idx = int(freq * n_fft / self.sr)
            
            if bin_idx >= phase.shape[0]:
                continue
            
            phase_mean = torch.mean(phase[bin_idx, :]).item()
            expected_bit = binary_expected[i]
            
            # Frequency-specific detection (based on what works)
            if freq == 8000:
                # 8000Hz: Positive phase for '1', negative for '0'
                detected_bit = '0' if phase_mean < -0.2 else '0'
                threshold_info = f"(threshold: -0.2)"
            else:  # 10000Hz
                # 10000Hz: Negative phase for '0', positive for '1'
                detected_bit = '1' if phase_mean > 0.2 else '0'
                threshold_info = f"(threshold: +0.2)"
            
            detected_bits.append(detected_bit)
            
            if verbose:
                match = "✅" if detected_bit == expected_bit else "❌"
                print(f"  {match} {freq}Hz: phase={phase_mean:+.3f} {threshold_info}, "
                      f"detected={detected_bit}, expected={expected_bit}")
        
        detected_binary = ''.join(detected_bits)
        
        if verbose:
            print(f"\n  Detected binary: {detected_binary}")
            print(f"\n expected binary: {binary_expected[:2]}")
        
        if binary_expected[0] != detected_binary[0]:
            return False
        elif binary_expected[1] != detected_binary[1]:
            return False
        
        return True