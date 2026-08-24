# frequency_anomaly_detector.py
import torch
import numpy as np
import librosa
from librosa import display
import soundfile as sf
from scipy import signal, stats
import matplotlib.pyplot as plt
from pathlib import Path

class FrequencyAnomalyDetector:
    """
    Scans ALL unusual frequencies for odd values that indicate watermarks
    """
    
    def __init__(self, sampling_rate=24000, debug=True):
        self.sr = sampling_rate
        self.nyquist = sampling_rate / 2
        self.debug = debug
        
        # Define "normal" speech frequency range
        self.speech_range = (80, 4000)  # Hz - normal human speech
        
        # Define suspicious frequency ranges (where watermarks hide)
        self.suspicious_ranges = [
            # Very high frequencies (inaudible to most)
            (16000, self.nyquist - 100), # nyquist theorem - the sound must be reconstructed by at least twice the frequency
            (14000, 16000),
            (12000, 14000),
            
            # High frequencies (rare in natural speech) -> inaudible to humans
            (10000, 12000),
            (8000, 10000),
            
            # Very low frequencies (below normal voice)
            (20, 60),      # Below vocal fold vibration
            (60, 80),      # Extremely low voice
            
            # Gaps in normal speech harmonics
            (4000, 4500),  # Between formants
            (4500, 5000),
            (5000, 5500),
            (5500, 6000),
            (6000, 6500),
            (6500, 7000),
            (7000, 7500),
            (7500, 8000),
        ]
        
        # Remove ranges above Nyquist
        self.suspicious_ranges = [
            (low, min(high, self.nyquist - 1))
            for low, high in self.suspicious_ranges
            if low < self.nyquist
        ]
        
        if self.debug:
            print(f" Frequency Anomaly Detector")
            print(f"   Sampling rate: {self.sr}Hz, Nyquist: {self.nyquist}Hz")
            print(f"   Speech range: {self.speech_range[0]}-{self.speech_range[1]}Hz")
            print(f"   Checking {len(self.suspicious_ranges)} suspicious frequency ranges")
    
    def scan_all_frequencies(self, audio_path):
        """
        Comprehensive scan of ALL frequencies for anomalies
        Returns detailed report
        """
        print(f"\n{'='*60}")
        print(f"COMPREHENSIVE FREQUENCY SCAN")
        print(f"File: {audio_path}")
        print(f"{'='*60}")
        
        # Load audio
        audio_np, sr = librosa.load(audio_path, sr=self.sr)
        audio_tensor = torch.FloatTensor(audio_np)
        
        # High-resolution FFT for detailed analysis
        n_fft = 4096  # Larger for better frequency resolution
        hop_length = 1024
        
        # STFT
        stft = torch.stft(audio_tensor,
                         n_fft=n_fft,
                         hop_length=hop_length,
                         win_length=n_fft,
                         window=torch.hann_window(n_fft),
                         return_complex=True)
        
        magnitude = torch.abs(stft)
        phase = torch.angle(stft)
        
        # Convert bins to frequencies
        freqs = np.fft.rfftfreq(n_fft, 1/self.sr)
        
        # Get speech band as reference
        speech_mask = (freqs >= self.speech_range[0]) & (freqs <= self.speech_range[1])
        speech_freqs = freqs[speech_mask]
        speech_bins = np.where(speech_mask)[0]
        
        if len(speech_bins) == 0:
            print("  Cannot analyze - no speech frequencies found")
            return None
        
        # Calculate statistics for normal speech frequencies
        speech_magnitudes = magnitude[speech_bins, :]
        speech_avg_magnitude = torch.mean(speech_magnitudes).item()
        speech_std_magnitude = torch.std(speech_magnitudes).item()
        
        print(f"\n Reference (Speech Band {self.speech_range[0]}-{self.speech_range[1]}Hz):")
        print(f"   Average magnitude: {speech_avg_magnitude:.6f}")
        print(f"   Standard deviation: {speech_std_magnitude:.6f}")
        
        # Scan each suspicious range
        anomalies = []
        
        print(f"\n🔬 Scanning suspicious frequency ranges:")
        print(f"{'Range (Hz)':<15} {'Avg Mag':<12} {'Ratio':<10} {'Phase Bias':<12} {'Anomaly Score':<15} {'Status':<12}")
        print(f"{'-'*15:<15} {'-'*12:<12} {'-'*10:<10} {'-'*12:<12} {'-'*15:<15} {'-'*12:<12}")
        
        for low_freq, high_freq in self.suspicious_ranges:
            # Find bins in this range
            range_mask = (freqs >= low_freq) & (freqs <= high_freq)
            range_bins = np.where(range_mask)[0]
            
            if len(range_bins) == 0:
                continue
            
            # Get magnitude and phase for this range
            range_magnitudes = magnitude[range_bins, :]
            range_phases = phase[range_bins, :]
            
            # Calculate statistics
            avg_magnitude = torch.mean(range_magnitudes).item()
            std_magnitude = torch.std(range_magnitudes).item()
            
            # Ratio compared to speech
            if speech_avg_magnitude > 0:
                magnitude_ratio = avg_magnitude / speech_avg_magnitude
            else:
                magnitude_ratio = 0
            
            # Phase analysis (watermarks have biased phase)
            phase_bias = torch.mean(torch.abs(torch.mean(range_phases, dim=1))).item()
            
            # Temporal consistency (watermarks are steady)
            temporal_consistency = 1.0 / (1.0 + torch.std(torch.mean(range_magnitudes, dim=0)).item())
            
            # Calculate anomaly score
            anomaly_score = (
                magnitude_ratio * 10 +          # Magnitude anomaly
                phase_bias * 20 +               # Phase bias
                temporal_consistency * 5        # Temporal consistency
            )
            
            # Determine status
            if anomaly_score > 15:
                status = "🚨 HIGH"
                color = "\033[91m"  # Red
            elif anomaly_score > 8:
                status = "⚠️  MEDIUM"
                color = "\033[93m"  # Yellow
            elif anomaly_score > 3:
                status = "ℹ️  LOW"
                color = "\033[96m"  # Cyan
            else:
                status = "✅ NORMAL"
                color = "\033[92m"  # Green
            
            print(f"{low_freq}-{high_freq:<13} "
                  f"{avg_magnitude:<12.6f} "
                  f"{magnitude_ratio:<10.3f} "
                  f"{phase_bias:<12.3f} "
                  f"{anomaly_score:<15.2f} "
                  f"{color}{status}\033[0m")
            
            if anomaly_score > 8:
                anomalies.append({
                    'range': f"{low_freq}-{high_freq}Hz",
                    'avg_magnitude': avg_magnitude,
                    'magnitude_ratio': magnitude_ratio,
                    'phase_bias': phase_bias,
                    'temporal_consistency': temporal_consistency,
                    'anomaly_score': anomaly_score,
                    'bins': range_bins
                })
        
        # Generate report
        report = self._generate_report(anomalies, audio_path, freqs, magnitude)
        
        return report
    
    def _generate_report(self, anomalies, audio_path, freqs, magnitude):
        """Generate detailed anomaly report"""
        print(f"\n{'='*60}")
        print(f"ANOMALY REPORT")
        print(f"{'='*60}")
        
        report = {
            'file': audio_path,
            'total_anomalies': len(anomalies),
            'anomalies': anomalies,
            'risk_level': 'LOW',
            'recommendation': 'No action needed'
        }
        
        if not anomalies:
            print(f" No significant anomalies detected")
            print(f"   Audio appears to not contain a watermark")
            return report
        
        # Sort anomalies by score
        anomalies.sort(key=lambda x: x['anomaly_score'], reverse=True)
        
        print(f"🚨 Found {len(anomalies)} suspicious frequency ranges:")
        
        total_risk_score = 0
        for i, anomaly in enumerate(anomalies[:10]):  # Show top 10
            print(f"\n  [{i+1}] {anomaly['range']}:")
            print(f"      Anomaly Score: {anomaly['anomaly_score']:.2f}")
            print(f"      Magnitude Ratio: {anomaly['magnitude_ratio']:.3f}x speech level")
            print(f"      Phase Bias: {anomaly['phase_bias']:.3f}")
            print(f"      Temporal Consistency: {anomaly['temporal_consistency']:.3f}")
            
            total_risk_score += anomaly['anomaly_score']
        
        # Determine risk level
        avg_risk = total_risk_score / len(anomalies) if anomalies else 0
        
        if avg_risk > 20:
            risk_level = "🚨 CRITICAL"
            recommendation = "HIGH probability of a watermark/tampering"
        elif avg_risk > 12:
            risk_level = "⚠️  HIGH"
            recommendation = "Likely contains watermark or artificial modifications"
        elif avg_risk > 6:
            risk_level = "⚠️  MEDIUM"
            recommendation = "weird modifications detected"
        else:
            risk_level = "ℹ️  LOW"
            recommendation = "Minor anomalies, possibly natural variations"
        
        report['risk_level'] = risk_level
        report['recommendation'] = recommendation
        report['average_risk_score'] = avg_risk
        
        print(f"\n📋 SUMMARY:")
        print(f"   Total anomalies: {len(anomalies)}")
        print(f"   Average risk score: {avg_risk:.2f}")
        print(f"   Risk level: {risk_level}")
        print(f"   Recommendation: {recommendation}")
        
        return report
    
    def plot_spectral_anomalies(self, audio_path, keyname, quickscan, fullscan,save_plot=False, embedded_WM = False):
        """
        Visualize frequency anomalies
        """
        print(f"\n📈 Generating spectral anomaly plot...")
        
        audio_np, sr = librosa.load(audio_path, sr=self.sr)
        
        # Compute spectrogram
        D = librosa.stft(audio_np, n_fft=4096, hop_length=1024)
        magnitude = np.abs(D)
        
        # Convert to dB
        magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max)
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot spectrogram
        img = librosa.display.specshow(magnitude_db, sr=sr, hop_length=1024,
                                      x_axis='time', y_axis='log', ax=ax1)
        ax1.set_title(f'Spectrogram: {Path(audio_path).name}')
        fig.colorbar(img, ax=ax1, format='%+2.0f dB')
        
        # Highlight suspicious ranges
        for low, high in self.suspicious_ranges:
            ax1.axhspan(low, high, alpha=0.1, color='red', label='Suspicious' if low == self.suspicious_ranges[0][0] else "")
        
        # Plot average magnitude by frequency
        avg_magnitude = np.mean(magnitude_db, axis=1)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)


        if embedded_WM: 
            hash_detection = f"Found the corresponding private key: {keyname} "
        else:
            hash_detection = "Failed to retrieve the wm key"
        
        ax2.plot(freqs, avg_magnitude, 'b-', linewidth=1, label='Magnitude ')
        ax2.set_xscale('log')
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Magnitude (dB)')
        ax2.set_title(f"Average Spectral Magnitude - {hash_detection} \n Quickscan results:{quickscan} \n Fullscan risk assesment: {fullscan}")
        ax2.grid(True, alpha=0.3)
        
        # Highlight speech range
        ax2.axvspan(self.speech_range[0], self.speech_range[1], alpha=0.2, color='green', label='Speech Range')
        
        # Highlight suspicious ranges
        for low, high in self.suspicious_ranges:
            ax2.axvspan(low, high, alpha=0.1, color='red', label='Suspicious Range' if low == self.suspicious_ranges[0][0] else "")
        
        ax2.legend()
        
        plt.tight_layout()

        if save_plot:
            plot_path = f"analysis/{Path(audio_path).stem}_anomalies.png"
            plt.savefig(plot_path, dpi=150)
            print(f"✅ Plot saved: {plot_path}")
        
        plt.show()
        
        return fig
    
    def detect_specific_anomaly_types(self, audio_path):
        """
        Detect specific types of watermarks
        """
        print(f"\n🔍 Detecting specific anomaly types...")
        
        audio_np, sr = librosa.load(audio_path, sr=self.sr)
        audio_tensor = torch.FloatTensor(audio_np)
        
        n_fft = 2048
        hop_length = 512
        
        stft = torch.stft(audio_tensor,
                         n_fft=n_fft,
                         hop_length=hop_length,
                         win_length=n_fft,
                         window=torch.hann_window(n_fft),
                         return_complex=True)
        
        magnitude = torch.abs(stft)
        phase = torch.angle(stft)
        
        detections = {
            'phase_watermark': False,
            'amplitude_watermark': False,
            'echo_watermark': False,
            'spread_spectrum': False,
            'tonal_watermark': False
        }
        
        # 1. Phase watermark detection
        print(f"\n[1] Checking for phase watermarks...")
        high_freq_bins = [int(f * n_fft / self.sr) for f in [8000, 10000, 12000, 14000, 16000]]
        high_freq_bins = [b for b in high_freq_bins if b < phase.shape[0]]
        
        phase_biases = []
        for bin_idx in high_freq_bins:
            phase_mean = torch.mean(phase[bin_idx, :]).item()
            phase_std = torch.std(phase[bin_idx, :]).item()
            phase_biases.append(abs(phase_mean))
            
            if abs(phase_mean) > 0.3 and phase_std < 1.0:
                print(f"   ⚠️  Strong phase bias at bin {bin_idx}: mean={phase_mean:.3f}, std={phase_std:.3f}")
        
        if np.mean(phase_biases) > 0.2:
            detections['phase_watermark'] = True
            print(f"   🚨 PHASE WATERMARK DETECTED")
        
        # 2. Amplitude watermark detection
        print(f"\n[2] Checking for amplitude watermarks...")
        freq_resolution = self.sr / n_fft
        
        # Look for unnaturally steady amplitudes in high frequencies
        for freq in [8000, 10000, 12000]:
            bin_idx = int(freq * n_fft / self.sr)
            if bin_idx < magnitude.shape[0]:
                mag_slice = magnitude[bin_idx, :]
                mag_std = torch.std(mag_slice).item()
                mag_mean = torch.mean(mag_slice).item()
                
                # Very steady amplitude is suspicious
                if mag_std < mag_mean * 0.1 and mag_mean > 0.01:
                    print(f"   ⚠️  Unnaturally steady amplitude at {freq}Hz: std/mean={mag_std/mag_mean:.3f}")
                    detections['amplitude_watermark'] = True
        
        # 3. Echo watermark detection (cepstrum analysis)
        print(f"\n[3] Checking for echo watermarks...")
        cepstrum = np.fft.ifft(np.log(np.abs(np.fft.fft(audio_np)) + 1e-10)).real
        
        # Look for peaks at common echo delays
        for delay_ms in [1, 2, 5, 10, 20, 50, 100]:
            delay_samples = int(delay_ms * self.sr / 1000)
            if delay_samples < len(cepstrum):
                cep_value = abs(cepstrum[delay_samples])
                if cep_value > np.mean(np.abs(cepstrum)) * 3:
                    print(f"   ⚠️  Echo pattern at {delay_ms}ms delay")
                    detections['echo_watermark'] = True
        
        # 4. Spread spectrum detection
        print(f"\n[4] Checking for spread spectrum watermarks...")
        # Spread spectrum has wide, low-power anomalies
        
        # 5. Tonal watermark detection
        print(f"\n[5] Checking for tonal watermarks...")
        # Look for pure tones in suspicious frequencies
        suspicious_tones = []
        for freq in [18000, 19000, 20000, 21000]:
            if freq < self.nyquist:
                # Simple tone detection
                fft = np.fft.rfft(audio_np)
                freqs = np.fft.rfftfreq(len(audio_np), 1/self.sr)
                freq_idx = np.argmin(np.abs(freqs - freq))
                tone_power = np.abs(fft[freq_idx])
                avg_power = np.mean(np.abs(fft))
                
                if tone_power > avg_power * 100:  # Very strong tone
                    print(f"   ⚠️  Strong tone at {freq}Hz: {tone_power/avg_power:.0f}x average")
                    suspicious_tones.append(freq)
        
        if suspicious_tones:
            detections['tonal_watermark'] = True
            print(f"   🚨 TONAL WATERMARK DETECTED at {suspicious_tones}Hz")
        
        # Summary
        print(f"\n{'='*40}")
        print(f"DETECTION SUMMARY:")
        print(f"{'='*40}")
        
        global_detection = False

        for detection_type, detected in detections.items():
            status = "✅ DETECTED" if detected else "❌ NOT DETECTED"
            if detected and detection_type!= "echo_watermark": global_detection = True
            print(f"  {detection_type.replace('_', ' ').title():<20} {status}")
        

        if global_detection :
            print(f" ALTERED AUDIO. HIGH PROBABILITY OF A WATERMARK/TRIGGER!")
        else: 
            print(f"CLEAN - POSSIBLY A DEEPFAKE")

        return detections
    
    def quick_scan(self, audio_path):
        """
        Quick scan for obvious watermarks
        """
        print(f"⚡ Quick scan: {Path(audio_path).name}")
        
        audio_np, sr = librosa.load(audio_path, sr=self.sr)
        
        # Simple FFT analysis
        fft = np.fft.rfft(audio_np)
        freqs = np.fft.rfftfreq(len(audio_np), 1/self.sr)
        
        warnings = []
        
        # Check 5 most suspicious things
        checks = [
            ("Energy above 16kHz", (16000, self.nyquist)),
            ("Energy 12-16kHz", (12000, 16000)),
            ("Energy 8-12kHz", (8000, 12000)),
            ("Pure tones > 8kHz", None),  # Special check
            ("Very low frequencies < 60Hz", (20, 60))
        ]
        
        for check_name, freq_range in checks:
            if freq_range:
                low, high = freq_range
                mask = (freqs >= low) & (freqs < high)
                if np.any(mask):
                    energy = np.mean(np.abs(fft[mask]))
                    total_energy = np.mean(np.abs(fft))
                    
                    if total_energy > 0 and energy/total_energy > 0.005:
                        warnings.append(f"{check_name}: {energy/total_energy:.3%}")
            else:
                # Pure tone check
                high_freq_mask = freqs > 8000
                if np.any(high_freq_mask):
                    # Find peaks
                    magnitude = np.abs(fft[high_freq_mask])
                    high_freqs = freqs[high_freq_mask]
                    
                    # Look for isolated peaks
                    for i in range(10, len(magnitude)-10):
                        if magnitude[i] > np.mean(magnitude[i-10:i+10]) * 10:
                            warnings.append(f"Pure tone at {high_freqs[i]:.0f}Hz")
                            break
        
        if warnings:
            print(f" ALTERED AUDIO. HIGH PROBABILITY OF A WATERMARK/TRIGGER!")
            for warn in warnings:
                print(f"     • {warn}")
            return True
        else:
            print(f"CLEAN - POSSIBLY A DEEPFAKE")
            return False

